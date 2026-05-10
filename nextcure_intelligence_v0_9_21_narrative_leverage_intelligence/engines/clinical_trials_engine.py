"""Live ClinicalTrials.gov intelligence lane.

Phase 1 goal:
- Pull compact live trial signals from ClinicalTrials.gov on each analysis run.
- Score and synthesize them into the four executive buckets.
- Preserve backend hooks so the same structured study records can later be persisted
  into a database without changing the executive UI contract.

This module intentionally avoids a Streamlit cache. While the prototype is on
Streamlit Community Cloud, each run fetches fresh data with small page sizes and
short timeouts, then fails gracefully if the upstream service is unavailable.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import UTC, datetime
import json
from typing import Any
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

from config.clinical_trials_sources import (
    CLINICAL_TRIALS_PAGE_SIZE,
    CLINICAL_TRIALS_TIMEOUT_SECONDS,
    CLINICAL_TRIAL_SEARCH_SPECS,
    ClinicalTrialSearchSpec,
)

API_BASE = "https://clinicaltrials.gov/api/v2/studies"


DIRECT_LANE_ORDER = ["CDH6 / Ovarian ADC", "B7-H4 ADC", "Ovarian ADC"]
SIDE_LANE_ORDER = ["Alzheimer's Side Channel", "Bone Disease Side Channel"]
LANE_DISPLAY = {
    "CDH6 / Ovarian ADC": "CDH6 / ovarian ADC",
    "B7-H4 ADC": "B7-H4 ADC",
    "Ovarian ADC": "ovarian ADC",
    "ADC Oncology": "broader oncology ADC",
    "Alzheimer's Side Channel": "Alzheimer's exploratory area",
    "Bone Disease Side Channel": "bone-disease exploratory area",
}


def _lane_label(lane: str) -> str:
    return LANE_DISPLAY.get(lane, lane.replace(" Side Channel", " exploratory area"))


def _join_labels(lanes: list[str]) -> str:
    labels = [_lane_label(lane) for lane in lanes]
    if not labels:
        return "the monitored clinical landscape"
    if len(labels) == 1:
        return labels[0]
    return ", ".join(labels[:-1]) + f", and {labels[-1]}"


@dataclass(frozen=True)
class TrialRecord:
    nct_id: str
    title: str
    sponsor: str
    phase: str
    status: str
    conditions: str
    interventions: str
    start_date: str
    last_update: str
    source_query: str
    lane: str
    url: str
    enrollment: str
    primary_outcomes: str
    secondary_outcomes: str
    eligibility_criteria: str
    countries: str
    collaborators: str
    sponsor_type: str


@dataclass(frozen=True)
class ClinicalTrialSignal:
    bucket: str
    title: str
    finding: str
    value: str
    evidence: str
    priority: int


@dataclass(frozen=True)
class ClinicalTrialsSummary:
    source_status: str
    fetched_at_utc: str
    total_trials: int
    active_trials: int
    lanes_covered: list[str]
    signals: list[ClinicalTrialSignal]
    trial_table: pd.DataFrame
    persistence_payload: list[dict[str, Any]]
    source_errors: list[str]

    @property
    def new_information(self) -> list[str]:
        return [s.finding for s in self.signals if s.bucket == "new_information"]

    @property
    def value_interpretation(self) -> list[str]:
        return [s.value for s in self.signals if s.bucket == "value"]

    @property
    def trend_inference(self) -> list[str]:
        return [s.finding for s in self.signals if s.bucket == "trend"]

    @property
    def positioning_implications(self) -> list[str]:
        return [s.finding for s in self.signals if s.bucket == "positioning"]


def _extract_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        return ", ".join(_extract_text(v) for v in value if _extract_text(v))
    if isinstance(value, dict):
        return ", ".join(_extract_text(v) for v in value.values() if _extract_text(v))
    return str(value).strip()


def _first_date(value: Any) -> str:
    if isinstance(value, dict):
        return str(value.get("date") or value.get("startDate") or value.get("completionDate") or "")
    return _extract_text(value)


def _phase(protocol: dict[str, Any]) -> str:
    phases = protocol.get("designModule", {}).get("phases")
    text = _extract_text(phases)
    return text or "Not specified"


def _sponsor(protocol: dict[str, Any]) -> str:
    lead = protocol.get("sponsorCollaboratorsModule", {}).get("leadSponsor", {})
    return _extract_text(lead.get("name")) or "Unknown sponsor"


def _interventions(protocol: dict[str, Any]) -> str:
    arms = protocol.get("armsInterventionsModule", {}).get("interventions", []) or []
    names = []
    for item in arms:
        name = item.get("name") if isinstance(item, dict) else None
        if name:
            names.append(str(name))
    return ", ".join(dict.fromkeys(names)) or "Not specified"


def _conditions(protocol: dict[str, Any]) -> str:
    return _extract_text(protocol.get("conditionsModule", {}).get("conditions")) or "Not specified"


def _status(protocol: dict[str, Any]) -> str:
    return _extract_text(protocol.get("statusModule", {}).get("overallStatus")) or "Unknown"


def _title(protocol: dict[str, Any]) -> str:
    id_module = protocol.get("identificationModule", {})
    return _extract_text(id_module.get("briefTitle") or id_module.get("officialTitle")) or "Untitled trial"


def _nct_id(protocol: dict[str, Any]) -> str:
    return _extract_text(protocol.get("identificationModule", {}).get("nctId"))


def _enrollment(protocol: dict[str, Any]) -> str:
    enrollment = protocol.get("designModule", {}).get("enrollmentInfo", {})
    count = enrollment.get("count") if isinstance(enrollment, dict) else None
    if count in (None, ""):
        return "Not specified"
    return str(count)


def _outcomes(protocol: dict[str, Any], key: str) -> str:
    outcomes = protocol.get("outcomesModule", {}).get(key, []) or []
    parts: list[str] = []
    for item in outcomes:
        if not isinstance(item, dict):
            continue
        measure = _extract_text(item.get("measure"))
        description = _extract_text(item.get("description"))
        if measure and description:
            parts.append(f"{measure}: {description}")
        elif measure:
            parts.append(measure)
        elif description:
            parts.append(description)
    return "; ".join(dict.fromkeys(parts)) or "Not specified"


def _eligibility_criteria(protocol: dict[str, Any]) -> str:
    text = _extract_text(protocol.get("eligibilityModule", {}).get("eligibilityCriteria"))
    return text or "Not specified"


def _countries(protocol: dict[str, Any]) -> str:
    locations = protocol.get("contactsLocationsModule", {}).get("locations", []) or []
    countries: list[str] = []
    for item in locations:
        if isinstance(item, dict):
            country = _extract_text(item.get("country"))
            if country and country not in countries:
                countries.append(country)
    return ", ".join(countries) or "Not specified"


def _collaborators(protocol: dict[str, Any]) -> str:
    module = protocol.get("sponsorCollaboratorsModule", {})
    collaborators = module.get("collaborators", []) or []
    names: list[str] = []
    for item in collaborators:
        if isinstance(item, dict):
            name = _extract_text(item.get("name"))
            if name and name not in names:
                names.append(name)
    return ", ".join(names) or "None listed"


def _sponsor_type_from_name(name: str) -> str:
    text = (name or "").lower()
    if any(token in text for token in ["university", "hospital", "institute", "center", "centre", "m.d. anderson", "massachusetts general", "national cancer institute", "nih"]):
        return "Academic / government"
    if any(token in text for token in ["bristol", "merck", "astrazeneca", "genmab", "gilead", "pfizer", "roche", "novartis", "eli lilly", "abbvie", "bayer", "sanofi", "johnson"]):
        return "Large pharma / established oncology"
    if any(token in text for token in ["biotech", "pharma", "therapeutics", "bioscience", "medicines", "biopharma", "bio", "limited", "ltd", "inc", "llc", "gmbh"]):
        return "Biotech / emerging sponsor"
    return "Other sponsor"


def _record_from_study(study: dict[str, Any], spec: ClinicalTrialSearchSpec) -> TrialRecord | None:
    protocol = study.get("protocolSection", {}) if isinstance(study, dict) else {}
    nct_id = _nct_id(protocol)
    if not nct_id:
        return None
    status_module = protocol.get("statusModule", {})
    return TrialRecord(
        nct_id=nct_id,
        title=_title(protocol),
        sponsor=_sponsor(protocol),
        phase=_phase(protocol),
        status=_status(protocol),
        conditions=_conditions(protocol),
        interventions=_interventions(protocol),
        start_date=_first_date(status_module.get("startDateStruct")),
        last_update=_first_date(status_module.get("lastUpdatePostDateStruct")),
        source_query=spec.query,
        lane=spec.label,
        url=f"https://clinicaltrials.gov/study/{nct_id}",
        enrollment=_enrollment(protocol),
        primary_outcomes=_outcomes(protocol, "primaryOutcomes"),
        secondary_outcomes=_outcomes(protocol, "secondaryOutcomes"),
        eligibility_criteria=_eligibility_criteria(protocol),
        countries=_countries(protocol),
        collaborators=_collaborators(protocol),
        sponsor_type=_sponsor_type_from_name(_sponsor(protocol)),
    )


def _request_payload(params: dict[str, str]) -> dict[str, Any]:
    url = f"{API_BASE}?{urlencode(params)}"
    request = Request(url, headers={"User-Agent": "NextCure-Intelligence-Prototype/0.9.13"})
    with urlopen(request, timeout=CLINICAL_TRIALS_TIMEOUT_SECONDS) as response:  # noqa: S310 - fixed public API endpoint
        return json.loads(response.read().decode("utf-8"))


def _fetch_spec(spec: ClinicalTrialSearchSpec) -> tuple[list[TrialRecord], str | None]:
    base_params = {
        "query.term": spec.query,
        "pageSize": str(CLINICAL_TRIALS_PAGE_SIZE),
        "format": "json",
    }
    attempts = [
        # Preferred if accepted by the upstream API: newest/most recently updated first.
        base_params | {"sort": "LastUpdatePostDate:desc"},
        # Safe fallback if the API rejects or changes sort syntax.
        base_params,
    ]
    last_error: str | None = None
    payload: dict[str, Any] | None = None
    for params in attempts:
        try:
            payload = _request_payload(params)
            break
        except Exception as exc:  # network/API failure should never break the dashboard
            last_error = f"{type(exc).__name__}: {exc}"

    if payload is None:
        return [], f"{spec.label}: {last_error or 'unknown upstream error'}"

    records: list[TrialRecord] = []
    for study in payload.get("studies", []) or []:
        record = _record_from_study(study, spec)
        if record is not None:
            records.append(record)
    return records, None


def _is_active(status: str) -> bool:
    text = status.lower()
    return any(token in text for token in ["recruiting", "active", "enrolling", "not yet recruiting"])


def _trial_table(records: list[TrialRecord]) -> pd.DataFrame:
    columns = [
        "Lane", "NCT ID", "Sponsor", "Sponsor Type", "Phase", "Status", "Title",
        "Conditions", "Interventions", "Primary Outcomes", "Secondary Outcomes",
        "Enrollment", "Countries", "Collaborators", "Start Date", "Last Update", "URL",
    ]
    if not records:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame([
        {
            "Lane": r.lane,
            "NCT ID": r.nct_id,
            "Sponsor": r.sponsor,
            "Sponsor Type": r.sponsor_type,
            "Phase": r.phase,
            "Status": r.status,
            "Title": r.title,
            "Conditions": r.conditions,
            "Interventions": r.interventions,
            "Primary Outcomes": r.primary_outcomes,
            "Secondary Outcomes": r.secondary_outcomes,
            "Enrollment": r.enrollment,
            "Countries": r.countries,
            "Collaborators": r.collaborators,
            "Start Date": r.start_date,
            "Last Update": r.last_update,
            "URL": r.url,
        }
        for r in records
    ])


def _summarize_lanes(records: list[TrialRecord]) -> dict[str, dict[str, Any]]:
    summary: dict[str, dict[str, Any]] = {}
    for r in records:
        lane = summary.setdefault(r.lane, {"count": 0, "active": 0, "sponsors": set(), "phases": set()})
        lane["count"] += 1
        lane["active"] += 1 if _is_active(r.status) else 0
        lane["sponsors"].add(r.sponsor)
        lane["phases"].add(r.phase)
    for lane in summary.values():
        lane["sponsors"] = sorted(lane["sponsors"])
        lane["phases"] = sorted(lane["phases"])
    return summary



def _lane_records(records: list[TrialRecord], lane_name: str) -> list[TrialRecord]:
    return [r for r in records if r.lane == lane_name]


def _active_records(records: list[TrialRecord]) -> list[TrialRecord]:
    return [r for r in records if _is_active(r.status)]


def _unique_values(records: list[TrialRecord], attr: str, exclude: set[str] | None = None) -> list[str]:
    excluded = exclude or set()
    values: list[str] = []
    for r in records:
        raw = getattr(r, attr, "") or ""
        for part in [x.strip() for x in str(raw).split(",") if x.strip()]:
            if part not in excluded and part not in values:
                values.append(part)
    return values


def _sponsor_phrase(records: list[TrialRecord]) -> str:
    sponsors = _unique_values(records, "sponsor", {"Unknown sponsor"})
    if not sponsors:
        return "sponsor detail not clearly listed"
    return ", ".join(sponsors)


def _sponsor_type_mix(records: list[TrialRecord]) -> str:
    counts: dict[str, int] = {}
    for r in records:
        counts[r.sponsor_type] = counts.get(r.sponsor_type, 0) + 1
    ordered = sorted(counts.items(), key=lambda x: x[1], reverse=True)
    return "; ".join(f"{label}: {count}" for label, count in ordered) or "Sponsor type detail unavailable"


def _country_phrase(records: list[TrialRecord]) -> str:
    countries = _unique_values(records, "countries", {"Not specified"})
    if not countries:
        return "country/site geography not consistently listed"
    return ", ".join(countries)


def _enrollment_read(records: list[TrialRecord]) -> str:
    values: list[int] = []
    for r in records:
        try:
            values.append(int(float(str(r.enrollment).replace(",", ""))))
        except Exception:
            pass
    if not values:
        return "enrollment size was not consistently available across the surfaced records"
    return f"listed enrollment sizes range from {min(values):,} to {max(values):,}, with median-style midpoint around {sorted(values)[len(values)//2]:,}"


def _trial_text(r: TrialRecord) -> str:
    return " ".join([
        r.title, r.conditions, r.interventions, r.primary_outcomes, r.secondary_outcomes,
        r.eligibility_criteria, r.countries, r.collaborators, r.sponsor, r.phase, r.status,
    ]).lower()


def _keyword_presence(records: list[TrialRecord], terms: list[str]) -> list[TrialRecord]:
    return [r for r in records if any(term.lower() in _trial_text(r) for term in terms)]


def _differentiation_reads(records: list[TrialRecord]) -> list[str]:
    if not records:
        return []
    reads: list[str] = []
    biomarker = _keyword_presence(records, ["biomarker", "expression", "positive", "selected", "selection", "stratified", "molecular", "ihc", "overexpress"])
    prior_therapy = _keyword_presence(records, ["platinum", "recurrent", "refractory", "resistant", "prior therapy", "previous therapy", "relapsed"])
    combo = _keyword_presence(records, ["combination", "combined", "pembrolizumab", "nivolumab", "paclitaxel", "carboplatin", "bevacizumab", "chemotherapy", "plus"])
    safety = _keyword_presence(records, ["safety", "tolerability", "dose limiting", "maximum tolerated", "recommended phase 2", "adverse event"])
    endpoints = _keyword_presence(records, ["overall response", "objective response", "progression-free", "duration of response", "dose limiting", "recommended phase 2"])

    if biomarker:
        reads.append(f"Patient-selection signal: {len(biomarker)} surfaced oncology record(s) contain biomarker, expression, positivity, or selection language. This is the part to watch because precision of patient selection is where a CDH6 story can become more than generic ADC exposure.")
    else:
        reads.append("Patient-selection signal: the surfaced oncology records did not consistently expose biomarker-selection language. That makes explicit CDH6 rationale and patient-selection clarity a potential messaging edge if supported by company data.")
    if prior_therapy:
        reads.append(f"Treatment-context signal: {len(prior_therapy)} record(s) reference recurrent, resistant, refractory, platinum, or prior-therapy language. That helps identify whether competitors are fighting in late-line salvage settings versus trying to move into cleaner earlier-line narratives.")
    if combo:
        reads.append(f"Combination signal: {len(combo)} record(s) include combination or partner-therapy language. If peers are leaning on combinations, a cleaner single-agent or better-tolerated positioning can become strategically important if the data support it.")
    if safety or endpoints:
        reads.append(f"Endpoint/safety signal: {len(set([r.nct_id for r in safety + endpoints]))} record(s) expose safety, tolerability, response, PFS, DOR, dose-limiting, or RP2D-style endpoint language. That is where the battlefield shifts from 'who has an ADC' to 'who can prove usable clinical benefit.'")
    return reads


def _phase_phrase(phases: list[str] | set[str]) -> str:
    clean = [p for p in sorted(phases) if p and p != "Not specified"]
    return ", ".join(clean[:4]) if clean else "phase detail not consistently specified"


def _clinical_activity_phrase(data: dict[str, Any], lane_name: str) -> str:
    active = int(data.get("active", 0) or 0)
    total = int(data.get("count", 0) or 0)
    label = _lane_label(lane_name)
    if total <= 0:
        return f"{label} did not contribute enough usable clinical signal to elevate this run"
    ratio = active / total
    if active >= 6 and ratio >= 0.75:
        return f"{label} is showing broad active clinical presence in this run"
    if active >= 3:
        return f"{label} remains meaningfully active in the current clinical sample"
    if active > 0:
        return f"{label} is present, but the signal is narrower than the larger monitored lanes"
    return f"{label} appeared in the clinical landscape, but active development was limited in this run"


def _phase_stage_phrase(phases: list[str] | set[str]) -> str:
    clean = {str(p).upper().replace(" ", "") for p in phases if p and p != "Not specified"}
    if any("PHASE3" in p for p in clean):
        return "the landscape includes late-stage programs, so the field is no longer purely exploratory"
    if any("PHASE2" in p for p in clean):
        return "mid-stage studies are present, which suggests the space is moving beyond first-in-human exploration"
    if any("PHASE1" in p for p in clean):
        return "the activity is still mostly early-stage, leaving room for differentiated clinical positioning"
    return "phase detail is inconsistent, so maturity should be interpreted cautiously"


def _maturity_label(phases: list[str] | set[str]) -> str:
    clean = {str(p).upper().replace(" ", "") for p in phases if p and p != "Not specified"}
    if any("PHASE3" in p for p in clean):
        return "late-stage anchor present"
    if any("PHASE2" in p for p in clean):
        return "mid-stage validation emerging"
    if any("PHASE1" in p for p in clean):
        return "early clinical field"
    return "maturity unclear"


def _theme_phrase(theme: str) -> str:
    mapping = {
        "biomarker / patient-selection language": "patient-selection / biomarker language",
        "combination strategy": "combination strategy",
        "ovarian / gynecologic focus": "ovarian / gynecologic focus",
        "antibody / ADC modality language": "antibody / ADC modality language",
    }
    return mapping.get(theme, theme)


def _theme_hits(records: list[TrialRecord]) -> dict[str, int]:
    theme_terms = {
        "biomarker / patient-selection language": ["biomarker", "expression", "positive", "selected", "selection", "stratified", "molecular"],
        "combination strategy": ["combination", "combined", "plus", "with pembrolizumab", "with chemotherapy", "with paclitaxel"],
        "ovarian / gynecologic focus": ["ovarian", "fallopian", "peritoneal", "gynecologic", "gynaecologic"],
        "antibody / ADC modality language": ["adc", "antibody drug", "antibody-drug", "antibody", "conjugate"],
    }
    counts = {theme: 0 for theme in theme_terms}
    for r in records:
        haystack = " ".join([r.title, r.conditions, r.interventions]).lower()
        for theme, terms in theme_terms.items():
            if any(term in haystack for term in terms):
                counts[theme] += 1
    return {theme: count for theme, count in counts.items() if count > 0}


def _top_theme_sentence(records: list[TrialRecord], scope: str) -> tuple[str, str] | None:
    hits = _theme_hits(records)
    if not hits:
        return None
    ranked = sorted(hits.items(), key=lambda item: item[1], reverse=True)
    top_theme, _ = ranked[0]
    other = [_theme_phrase(name) for name, _count in ranked[1:3]]
    detail = f"; secondary themes include {', '.join(other)}" if other else ""
    return (
        f"Across {scope}, the strongest repeated trial-design language is {_theme_phrase(top_theme)}{detail}.",
        "This matters because repeated protocol language reveals what sponsors are choosing to emphasize clinically, which is more useful than simply knowing that studies exist.",
    )


def _fragmentation_read(records: list[TrialRecord], lane_names: list[str]) -> str:
    lane_count = len(lane_names)
    sponsor_count = len({r.sponsor for r in records if r.sponsor and r.sponsor != "Unknown sponsor"})
    phases = {r.phase for r in records if r.phase and r.phase != "Not specified"}
    maturity = _phase_stage_phrase(phases)
    if sponsor_count >= 5 and lane_count >= 2:
        return (
            f"The direct oncology battlefield is active but fragmented across multiple sponsors; {maturity}. "
            "That is not automatically good or bad. The edge is to make the CDH6 / ovarian ADC story sharper than the category itself: why this target, why this patient population, and why the approach can stand out inside a crowded ADC conversation."
        )
    if sponsor_count >= 2:
        return (
            f"The direct oncology battlefield has multiple active sponsors but is not overwhelmingly broad in this sample; {maturity}. "
            "The edge is focus: use the clinical landscape to show that the category is alive while keeping the differentiation narrative specific to NextCure's own program rather than generic ADC momentum."
        )
    return (
        f"The direct oncology signal is present but narrow in this run; {maturity}. "
        "The edge is selectivity: avoid overstating category heat and instead emphasize the most defensible clinical angle supported by NextCure's own data and upcoming catalysts."
    )


def _latest_update_sentence(records: list[TrialRecord]) -> str | None:
    latest = sorted(_active_records(records), key=lambda r: r.last_update or "", reverse=True)[:4]
    if not latest:
        return None
    pieces = []
    for r in latest:
        phase = f", {r.phase}" if r.phase and r.phase != "Not specified" else ""
        pieces.append(f"{r.sponsor} — {_lane_label(r.lane)}{phase} [{r.nct_id}]")
    return "Recent clinical-record movement worth knowing: " + "; ".join(pieces) + "."


def _phase_mix(records: list[TrialRecord]) -> str:
    order = ["EARLY_PHASE1", "PHASE1", "PHASE2", "PHASE3", "PHASE4"]
    counts: dict[str, int] = {}
    for r in records:
        phase = (r.phase or "Not specified").upper().replace(" ", "")
        counts[phase] = counts.get(phase, 0) + 1
    parts = []
    for key in order:
        if key in counts:
            parts.append(f"{key.replace('_', ' ')}: {counts[key]}")
    for key, val in sorted(counts.items()):
        if key not in order and key != "NOTSPECIFIED":
            parts.append(f"{key}: {val}")
    if counts.get("NOTSPECIFIED"):
        parts.append(f"phase not specified: {counts['NOTSPECIFIED']}")
    return "; ".join(parts) or "phase mix not available"


def _phase_anchor_sponsors(records: list[TrialRecord], phase_token: str = "PHASE3") -> list[str]:
    names: list[str] = []
    for r in records:
        if phase_token in (r.phase or "").upper().replace(" ", "") and r.sponsor not in names:
            names.append(r.sponsor)
    return names


def _lane_profile_sentence(records: list[TrialRecord], lane: str) -> str:
    lane_recs = _lane_records(records, lane)
    if not lane_recs:
        return f"{_lane_label(lane)}: no usable live clinical profile in this run."
    anchors = _phase_anchor_sponsors(lane_recs, "PHASE3")
    anchor_phrase = f" Late-stage anchor sponsor(s): {', '.join(anchors)}." if anchors else " No Phase 3 anchor was surfaced in this lane in this run."
    return (
        f"{_lane_label(lane)} profile — sponsors: {_sponsor_phrase(lane_recs)}. "
        f"Phase mix: {_phase_mix(lane_recs)}. "
        f"Sponsor mix: {_sponsor_type_mix(lane_recs)}. "
        f"Geography: {_country_phrase(lane_recs)}. "
        f"Enrollment signal: {_enrollment_read(lane_recs)}."
        f"{anchor_phrase}"
    )


def _battlefield_edge_sentence(ovarian_records: list[TrialRecord], b7h4_records: list[TrialRecord]) -> str:
    ovarian_anchors = _phase_anchor_sponsors(ovarian_records, "PHASE3")
    sponsor_mix = _sponsor_type_mix(ovarian_records) if ovarian_records else "Sponsor type detail unavailable"
    if ovarian_anchors:
        return (
            f"Ovarian ADC is not an empty or purely early-stage field; Phase 3 anchor sponsor(s) surfaced: {', '.join(ovarian_anchors)}. "
            f"The useful edge is not claiming first-mover category novelty. It is sharper CDH6-specific positioning inside a field that still shows sponsor fragmentation ({sponsor_mix}). "
            "That gives leadership a better board/investor framing: the category is validated enough to matter, but not so consolidated that a clear CDH6 rationale, patient-selection story, and catalyst path cannot stand out."
        )
    return (
        f"Ovarian ADC activity is visible but the current live pull did not surface a Phase 3 anchor inside the ovarian-linked set. Sponsor mix: {sponsor_mix}. "
        "That creates a different edge: the field is active enough to validate attention, while the clinical narrative may still be shaped by whoever can communicate the cleanest target rationale and patient-selection logic."
    )



def _sponsor_segments(records: list[TrialRecord]) -> str:
    buckets: dict[str, list[str]] = {
        "large pharma / established oncology": [],
        "biotech / emerging sponsor": [],
        "academic / government": [],
        "other sponsor": [],
    }
    for r in records:
        name = r.sponsor.strip() or "Unknown sponsor"
        if name == "Unknown sponsor":
            continue
        key = r.sponsor_type.lower()
        if "large pharma" in key:
            bucket = "large pharma / established oncology"
        elif "biotech" in key:
            bucket = "biotech / emerging sponsor"
        elif "academic" in key:
            bucket = "academic / government"
        else:
            bucket = "other sponsor"
        if name not in buckets[bucket]:
            buckets[bucket].append(name)
    parts = []
    for label, names in buckets.items():
        if names:
            parts.append(f"{label}: {', '.join(names)}")
    return "; ".join(parts) or "sponsor segmentation was not available"


def _endpoint_strategy_read(records: list[TrialRecord]) -> str:
    if not records:
        return "Endpoint strategy could not be assessed from the surfaced records."
    categories = {
        "response and tumor-control endpoints": ["objective response", "overall response", "orr", "response rate", "duration of response", "dor", "disease control"],
        "time-to-event endpoints": ["progression-free", "pfs", "overall survival", "os", "time to"],
        "dose/safety endpoints": ["safety", "tolerability", "dose limiting", "maximum tolerated", "recommended phase 2", "rp2d", "adverse event"],
    }
    hits: dict[str, list[str]] = {k: [] for k in categories}
    for r in records:
        haystack = " ".join([r.primary_outcomes, r.secondary_outcomes, r.title]).lower()
        for label, terms in categories.items():
            if any(term in haystack for term in terms) and r.nct_id not in hits[label]:
                hits[label].append(r.nct_id)
    ordered = [(label, ids) for label, ids in hits.items() if ids]
    if not ordered:
        return "Endpoint strategy is not consistently exposed in the surfaced records, so trial maturity should be judged more from phase, sponsor type, and enrollment design."
    phrases = [f"{label} in {len(ids)} study/studies" for label, ids in ordered]
    leader = max(ordered, key=lambda item: len(item[1]))[0]
    return f"Endpoint emphasis: {', '.join(phrases)}. The most visible endpoint posture is {leader}, which helps show whether competitors are optimizing for early activity signals, durability, or dose usability."


def _patient_selection_read(records: list[TrialRecord]) -> str:
    biomarker = _keyword_presence(records, ["biomarker", "expression", "positive", "selected", "selection", "stratified", "molecular", "ihc", "overexpress", "cdh6", "b7-h4", "b7h4"])
    prior = _keyword_presence(records, ["platinum", "recurrent", "refractory", "resistant", "relapsed", "prior therapy", "previous therapy", "after", "progressed"])
    if biomarker and prior:
        return f"Patient-selection read: {len({r.nct_id for r in biomarker})} study/studies expose biomarker, target-expression, or selection language and {len({r.nct_id for r in prior})} study/studies expose recurrent, refractory, resistant, platinum, relapsed, or prior-therapy language. The useful edge is seeing whether competitors are defining who should receive the ADC, not just whether they have an ADC."
    if biomarker:
        return f"Patient-selection read: {len({r.nct_id for r in biomarker})} study/studies expose biomarker, target-expression, or selection language. This is where a CDH6 story can become sharper than generic ovarian ADC exposure if the target rationale is communicated clearly."
    if prior:
        return f"Treatment-context read: {len({r.nct_id for r in prior})} study/studies expose recurrent, refractory, resistant, platinum, relapsed, or prior-therapy language. This helps separate late-line salvage positioning from broader ovarian oncology ambition."
    return "Patient-selection read: biomarker and treatment-line language were not strongly visible in the surfaced records. That absence itself matters because a clearer CDH6 patient-selection rationale can become more distinctive if supported by NextCure's own evidence."


def _combination_read(records: list[TrialRecord]) -> str:
    combo = _keyword_presence(records, ["combination", "combined", "pembrolizumab", "nivolumab", "paclitaxel", "carboplatin", "bevacizumab", "chemotherapy", "plus", "with"])
    if not combo:
        return "Combination read: the surfaced records do not strongly point to combination-heavy positioning. That keeps attention on target rationale, monotherapy activity, tolerability, and patient selection rather than assuming combinations are the main battlefield."
    return f"Combination read: {len({r.nct_id for r in combo})} study/studies contain combination or partner-therapy language. If competitors lean on combinations, the strategic question becomes whether a program can show cleaner single-agent contribution, better tolerability, or a clearer role in the treatment sequence."


def _geography_depth_read(records: list[TrialRecord]) -> str:
    countries = _unique_values(records, "countries", {"Not specified"})
    if not countries:
        return "Geography read: trial-site country detail was not consistently visible."
    regions = []
    lower = {c.lower() for c in countries}
    if "united states" in lower:
        regions.append("U.S.")
    if any(c in lower for c in {"china", "hong kong", "taiwan", "korea, republic of", "japan", "singapore"}):
        regions.append("Asia-Pacific")
    if any(c in lower for c in {"france", "germany", "spain", "italy", "united kingdom", "netherlands", "belgium", "poland"}):
        regions.append("Europe")
    region_phrase = f" Region signal: {', '.join(regions)}." if regions else ""
    return f"Geography read: surfaced countries include {', '.join(countries)}.{region_phrase} Broad geography can indicate operational seriousness; narrow geography can indicate earlier or more localized development."


def _enrollment_depth_read(records: list[TrialRecord]) -> str:
    values: list[tuple[int, TrialRecord]] = []
    for r in records:
        try:
            values.append((int(float(str(r.enrollment).replace(',', ''))), r))
        except Exception:
            pass
    if not values:
        return "Enrollment read: enrollment size was not consistently available, so confidence should lean more on phase, sponsor type, and protocol design."
    values.sort(key=lambda x: x[0], reverse=True)
    top_n = values[:3]
    top_text = "; ".join(f"{r.sponsor} {r.phase} {n:,} planned/actual participants" for n, r in top_n)
    return f"Enrollment read: the largest surfaced enrollment signals are {top_text}. Larger enrollment can indicate seriousness or later-stage breadth; smaller enrollment often points to exploratory signal-finding."


def _board_ammunition_read(records: list[TrialRecord]) -> str:
    if not records:
        return "No board-level clinical ammunition was available from this source run."
    sponsors = _sponsor_segments(records)
    endpoint = _endpoint_strategy_read(records)
    selection = _patient_selection_read(records)
    combo = _combination_read(records)
    return (
        "Board/investor ammunition from ClinicalTrials.gov: "
        f"1) sponsor map — {sponsors}. "
        f"2) {endpoint} "
        f"3) {selection} "
        f"4) {combo}"
    )


def _edge_read(records: list[TrialRecord], lane_name: str) -> str:
    lane_recs = _lane_records(records, lane_name)
    if not lane_recs:
        return f"{_lane_label(lane_name)}: no edge read available from this run."
    phase3 = _phase_anchor_sponsors(lane_recs, "PHASE3")
    phase2 = _phase_anchor_sponsors(lane_recs, "PHASE2")
    sponsors = _unique_values(lane_recs, "sponsor", {"Unknown sponsor"})
    sponsor_count = len(sponsors)
    if phase3 and sponsor_count >= 4:
        setup = f"{_lane_label(lane_name)} has late-stage anchor sponsor(s) ({', '.join(phase3)}) plus a broader sponsor set ({', '.join(sponsors)})."
        edge = "That points to a validated but contested field: the edge is not novelty; the edge is whether NextCure can make CDH6 feel more precise, more biologically justified, and better timed than broad ADC category exposure."
    elif phase2 or phase3:
        anchors = phase3 or phase2
        setup = f"{_lane_label(lane_name)} has visible mid/late clinical anchors ({', '.join(anchors)}) but does not look fully consolidated in this pull."
        edge = "That creates room for a differentiated clinical narrative if NextCure can clearly explain target selection, patient fit, and evidence path."
    else:
        setup = f"{_lane_label(lane_name)} appears active but mainly earlier-stage in this pull, with sponsors including {', '.join(sponsors)}."
        edge = "That is a shapeable battlefield: the edge is establishing clinical credibility and narrative specificity before the space becomes more crowded or later-stage."
    return f"{setup} {edge}"


def _edge_read_for_records(label: str, lane_recs: list[TrialRecord]) -> str:
    if not lane_recs:
        return f"{label}: no edge read available from this run."
    phase3 = _phase_anchor_sponsors(lane_recs, "PHASE3")
    phase2 = _phase_anchor_sponsors(lane_recs, "PHASE2")
    sponsors = _unique_values(lane_recs, "sponsor", {"Unknown sponsor"})
    sponsor_count = len(sponsors)
    if phase3 and sponsor_count >= 4:
        setup = f"{label} has late-stage anchor sponsor(s) ({', '.join(phase3)}) plus a broader sponsor set ({', '.join(sponsors)})."
        edge = "That points to a validated but contested field: the edge is not novelty; the edge is whether NextCure can make CDH6 feel more precise, more biologically justified, and better timed than broad ADC category exposure."
    elif phase2 or phase3:
        anchors = phase3 or phase2
        setup = f"{label} has visible mid/late clinical anchors ({', '.join(anchors)}) but does not look fully consolidated in this pull."
        edge = "That creates room for a differentiated clinical narrative if NextCure can clearly explain target selection, patient fit, and evidence path."
    else:
        setup = f"{label} appears active but mainly earlier-stage in this pull, with sponsors including {', '.join(sponsors)}."
        edge = "That is a shapeable battlefield: the edge is establishing clinical credibility and narrative specificity before the space becomes more crowded or later-stage."
    return f"{setup} {edge}"



# --- v0.9.21: narrative-leverage clinical intelligence helpers -----------------


def _count_phase(records: list[TrialRecord], token: str) -> int:
    token = token.upper().replace(" ", "")
    return sum(1 for r in records if token in (r.phase or "").upper().replace(" ", ""))


def _sponsors_for_phase(records: list[TrialRecord], token: str) -> list[str]:
    token = token.upper().replace(" ", "")
    names: list[str] = []
    for r in records:
        if token in (r.phase or "").upper().replace(" ", "") and r.sponsor not in names and r.sponsor != "Unknown sponsor":
            names.append(r.sponsor)
    return names


def _all_sponsors(records: list[TrialRecord]) -> str:
    names = _unique_values(records, "sponsor", {"Unknown sponsor"})
    return ", ".join(names) if names else "no named sponsors surfaced"


def _sponsor_segments_named(records: list[TrialRecord]) -> str:
    buckets: dict[str, list[str]] = {
        "established oncology / pharma": [],
        "emerging or specialist developers": [],
        "academic / government": [],
        "other named sponsors": [],
    }
    for r in records:
        name = r.sponsor.strip()
        if not name or name == "Unknown sponsor":
            continue
        sponsor_type = r.sponsor_type.lower()
        if "large pharma" in sponsor_type:
            key = "established oncology / pharma"
        elif "biotech" in sponsor_type:
            key = "emerging or specialist developers"
        elif "academic" in sponsor_type:
            key = "academic / government"
        else:
            key = "other named sponsors"
        if name not in buckets[key]:
            buckets[key].append(name)
    parts = [f"{label}: {', '.join(names)}" for label, names in buckets.items() if names]
    return "; ".join(parts) if parts else "sponsor segmentation was not available"


def _phase_architecture_short(records: list[TrialRecord]) -> str:
    phase3 = _sponsors_for_phase(records, "PHASE3")
    phase2 = _sponsors_for_phase(records, "PHASE2")
    phase1 = _sponsors_for_phase(records, "PHASE1")
    parts: list[str] = []
    if phase3:
        parts.append(f"Phase 3 anchor: {', '.join(phase3)}")
    if phase2:
        parts.append(f"Phase 2/mid-stage: {', '.join(phase2)}")
    if phase1:
        parts.append(f"early-stage: {', '.join(phase1)}")
    return "; ".join(parts) if parts else "phase architecture was not clearly exposed"


def _signal_records(records: list[TrialRecord], terms: list[str]) -> list[TrialRecord]:
    return _keyword_presence(records, terms)


def _signal_strength(records: list[TrialRecord], terms: list[str]) -> tuple[str, list[TrialRecord]]:
    hits = _signal_records(records, terms)
    unique = {r.nct_id for r in hits}
    if not records:
        return "not assessable", []
    ratio = len(unique) / max(1, len({r.nct_id for r in records}))
    if len(unique) >= 3 and ratio >= 0.45:
        return "prominent", hits
    if unique:
        return "present", hits
    return "not prominent", []


def _landscape_structure(records: list[TrialRecord]) -> str:
    sponsors = _unique_values(records, "sponsor", {"Unknown sponsor"})
    p3 = _count_phase(records, "PHASE3")
    p2 = _count_phase(records, "PHASE2")
    if p3 >= 3:
        return "maturing with several late-stage anchors"
    if p3 >= 1 and len(sponsors) >= 6:
        return "clinically credible but not narratively owned"
    if p3 >= 1:
        return "validated by at least one late-stage anchor, but still shapeable"
    if p2 >= 2:
        return "mid-stage and still open for narrative ownership"
    if len(sponsors) >= 4:
        return "active but still early and fragmented"
    return "narrow and still developing"


def _narrative_owner_read(records: list[TrialRecord], label: str) -> str:
    sponsors = _unique_values(records, "sponsor", {"Unknown sponsor"})
    phase3 = _sponsors_for_phase(records, "PHASE3")
    if not records:
        return f"{label}: no reliable narrative-ownership read from this run."
    if len(phase3) == 1 and len(sponsors) >= 4:
        return (
            f"{label}: {phase3[0]} is the only surfaced Phase 3 anchor, but the sponsor set is broader ({', '.join(sponsors)}). "
            "That suggests maturity without full narrative consolidation: one late-stage name creates validation, while the broader field still leaves room for sharper target-specific framing."
        )
    if len(phase3) >= 2:
        return (
            f"{label}: multiple Phase 3 anchors are present ({', '.join(phase3)}), so the lane is becoming harder to own through category participation alone. "
            "In that setting, differentiation has to come from patient definition, sequencing, tolerability, or cleaner evidence quality."
        )
    return (
        f"{label}: no clear Phase 3 owner surfaced in this run. The lane is still shapeable, which makes narrative ownership more available if the clinical rationale is specific and evidence-backed."
    )


def _protocol_leverage_read(records: list[TrialRecord], label: str) -> str:
    patient_strength, patient_hits = _signal_strength(records, [
        "biomarker", "expression", "positive", "selected", "selection", "stratified", "molecular", "ihc", "overexpress", "cdh6", "b7-h4", "b7h4"
    ])
    combo_strength, combo_hits = _signal_strength(records, [
        "combination", "combined", "pembrolizumab", "nivolumab", "paclitaxel", "carboplatin", "bevacizumab", "chemotherapy", " plus ", " with "
    ])
    safety_strength, safety_hits = _signal_strength(records, [
        "safety", "tolerability", "dose limiting", "maximum tolerated", "recommended phase 2", "rp2d", "adverse event"
    ])
    response_strength, response_hits = _signal_strength(records, [
        "objective response", "overall response", "orr", "duration of response", "dor", "progression-free", "pfs", "overall survival"
    ])

    levers: list[str] = []
    if patient_strength == "prominent":
        levers.append("patient-selection language is already prominent, so the advantage is not merely saying 'selected patients'; it is owning the most credible target-expression rationale")
    elif patient_strength == "present":
        levers.append("patient-selection language is present but not dominant, leaving room for a sharper target-defined patient story")
    else:
        levers.append("patient-selection language is not prominent, which may leave a narrative opening for a cleaner CDH6-defined patient thesis if supported by data")

    if combo_strength == "prominent":
        levers.append("combination language is prominent, so cleaner single-agent contribution, tolerability, or sequencing could become a useful counter-position")
    elif combo_strength == "present":
        levers.append("combination language is present but not universal, making treatment sequencing worth watching")

    if safety_strength in {"prominent", "present"} or response_strength in {"prominent", "present"}:
        levers.append("protocol endpoints keep the real burden on usable benefit: response, durability, dose, safety, and tolerability rather than ADC ownership alone")

    return f"{label}: " + "; ".join(levers) + "."


def _clinical_leverage_thesis(cdh6_records: list[TrialRecord], ovarian_records: list[TrialRecord], b7h4_records: list[TrialRecord]) -> str:
    if cdh6_records:
        return (
            "The highest-value clinical read is not that ovarian ADC activity exists; it is that CDH6 can still be separated from the broader ovarian ADC category. "
            f"CDH6-specific sponsors surfaced here are {_all_sponsors(cdh6_records)}. "
            f"{_narrative_owner_read(cdh6_records, 'CDH6 / ovarian ADC')} "
            "That gives leadership a more useful answer than 'the space is crowded': CDH6 should be defended as a target-specific thesis, not blended into generic ADC enthusiasm."
        )
    if ovarian_records:
        return (
            f"The ovarian ADC landscape is {_landscape_structure(ovarian_records)}. Sponsors surfaced here are {_all_sponsors(ovarian_records)}. "
            "The useful read is that broad ovarian ADC attention can validate the category, but the company-specific edge still has to come from target specificity and evidence quality."
        )
    if b7h4_records:
        return (
            f"B7-H4 is the strongest gynecologic-oncology comparator in this run. Sponsors surfaced here are {_all_sponsors(b7h4_records)}. "
            "Use it as an attention read-through, not as a substitute for CDH6 positioning."
        )
    return "The current live pull did not provide enough direct ovarian/CDH6 structure to support a strong clinical edge read."


def _recent_movement_read(records: list[TrialRecord]) -> str | None:
    latest = sorted(_active_records(records), key=lambda r: r.last_update or "", reverse=True)[:4]
    if not latest:
        return None
    pieces = []
    for r in latest:
        phase = f" {r.phase}" if r.phase and r.phase != "Not specified" else ""
        pieces.append(f"{r.sponsor} ({_lane_label(r.lane)}{phase}; {r.nct_id})")
    return (
        "Recent live-trial movement surfaced at " + "; ".join(pieces) + ". "
        "These are not automatically threats; they are the names to have ready when an investor asks what changed in the monitored landscape."
    )


def _investor_questions_read(cdh6_records: list[TrialRecord], ovarian_records: list[TrialRecord], b7h4_records: list[TrialRecord]) -> str:
    parts: list[str] = []
    if ovarian_records:
        parts.append(
            f"If asked whether ovarian ADC is crowded: yes, but this run reads as {_landscape_structure(ovarian_records)}; named sponsors are {_all_sponsors(ovarian_records)}."
        )
    if cdh6_records:
        parts.append(
            f"If asked what is specifically CDH6-linked: sponsors are {_all_sponsors(cdh6_records)}; {_phase_architecture_short(cdh6_records)}."
        )
    if b7h4_records:
        parts.append(
            f"If asked how B7-H4 fits: it is an adjacent gynecologic-oncology attention comparator with sponsors {_all_sponsors(b7h4_records)}, but it should not be treated as the same target story."
        )
    return " ".join(parts) if parts else "No direct investor-question read was strong enough to elevate from this run."


def _trend_read(cdh6_records: list[TrialRecord], ovarian_records: list[TrialRecord], b7h4_records: list[TrialRecord]) -> str:
    reads: list[str] = []
    if cdh6_records:
        reads.append(
            f"CDH6 / ovarian ADC: {_landscape_structure(cdh6_records)}; {_phase_architecture_short(cdh6_records)}. {_protocol_leverage_read(cdh6_records, 'Potential leverage')}"
        )
    if ovarian_records:
        reads.append(
            f"Broad ovarian ADC: {_landscape_structure(ovarian_records)}; named sponsors are {_all_sponsors(ovarian_records)}. This is category context, not the full company-specific thesis."
        )
    if b7h4_records:
        reads.append(
            f"B7-H4 ADC: {_landscape_structure(b7h4_records)}; {_phase_architecture_short(b7h4_records)}. This remains an adjacent attention read-through rather than a replacement for CDH6."
        )
    return " ".join(reads) if reads else "No direct target-specific clinical trend was strong enough to elevate from this run."


def _database_ready_note(records: list[TrialRecord]) -> str:
    # Future-adaptivity hook: describes what the current heuristic engine uses without exposing it in executive prose.
    fields = "sponsor, sponsor type, phase, status, title, intervention, condition, endpoints, eligibility criteria, enrollment, geography, collaborators, and update date"
    return f"Adaptive source fields used: {fields}. Current run preserved {len(records)} structured records for future database-backed longitudinal comparison."


def _build_signals(records: list[TrialRecord], errors: list[str]) -> list[ClinicalTrialSignal]:
    signals: list[ClinicalTrialSignal] = []
    if not records:
        detail = "ClinicalTrials.gov did not provide enough usable signal to support a clinical-landscape conclusion in this run."
        if errors:
            detail += " Source diagnostics were captured without interrupting the dashboard."
        return [ClinicalTrialSignal(
            bucket="new_information",
            title="ClinicalTrials.gov source check",
            finding=detail,
            value="This prevents the dashboard from overstating external clinical intelligence when the source pull is degraded or empty.",
            evidence="; ".join(errors[:3]) if errors else "No matching records returned.",
            priority=99,
        )]

    cdh6_records = _lane_records(records, "CDH6 / Ovarian ADC")
    b7h4_records = _lane_records(records, "B7-H4 ADC")
    ovarian_records = _lane_records(records, "Ovarian ADC")
    adc_records = _lane_records(records, "ADC Oncology")
    side_records = [r for r in records if r.lane in SIDE_LANE_ORDER]
    focus_records = cdh6_records or ovarian_records or b7h4_records

    if focus_records:
        signals.append(ClinicalTrialSignal(
            bucket="new_information",
            title="Clinical narrative leverage",
            finding=_clinical_leverage_thesis(cdh6_records, ovarian_records, b7h4_records),
            value="The useful new information is the structure of the clinical battlefield: whether the lane is owned, shapeable, broad, late-stage, or still open for more precise narrative positioning.",
            evidence=_database_ready_note(focus_records),
            priority=1,
        ))

    recent = _recent_movement_read(records)
    if recent:
        signals.append(ClinicalTrialSignal(
            bucket="new_information",
            title="Recent named clinical movement",
            finding=recent,
            value="Recent movement is only valuable when it becomes a prepared conversation map, not a raw update list.",
            evidence="; ".join(f"{r.nct_id}: {r.sponsor} — {r.title}" for r in sorted(_active_records(records), key=lambda r: r.last_update or "", reverse=True)[:6]),
            priority=2,
        ))

    if focus_records:
        signals.append(ClinicalTrialSignal(
            bucket="value",
            title="Investor-question ammunition",
            finding=_investor_questions_read(cdh6_records, ovarian_records, b7h4_records),
            value=(
                "The edge is not proving that the space is active. The edge is having a specific answer to the next question: who appears to own the lane, where CDH6 is distinct, why B7-H4 is only a comparator, and what clinical proof points will matter next."
            ),
            evidence=f"Sponsor segmentation: {_sponsor_segments_named(focus_records)}. {_phase_architecture_short(focus_records)}.",
            priority=3,
        ))
        signals.append(ClinicalTrialSignal(
            bucket="value",
            title="Protocol leverage read",
            finding=_protocol_leverage_read(focus_records, "Clinical protocol structure"),
            value=(
                "This is where the ClinicalTrials lane starts becoming strategic: protocols reveal what competitors must prove, which can expose openings around patient definition, sequencing, single-agent clarity, tolerability, and evidence quality."
            ),
            evidence=_database_ready_note(focus_records),
            priority=4,
        ))

    signals.append(ClinicalTrialSignal(
        bucket="trend",
        title="Target-specific battlefield structure",
        finding=_trend_read(cdh6_records, ovarian_records, b7h4_records),
        value="The trend read should remain target-specific: CDH6, broad ovarian ADC, and B7-H4 create different investor questions and should not be collapsed into one ADC headline.",
        evidence=_database_ready_note(cdh6_records + ovarian_records + b7h4_records),
        priority=5,
    ))

    if adc_records:
        signals.append(ClinicalTrialSignal(
            bucket="trend",
            title="ADC category weather",
            finding=(
                f"Broad ADC oncology activity remains category weather rather than the core company thesis. Named broader ADC sponsors surfaced here are {_all_sponsors(adc_records)}. {_phase_architecture_short(adc_records)}."
            ),
            value="This can support attention to the category, but it should not replace the CDH6-specific positioning answer.",
            evidence=_database_ready_note(adc_records),
            priority=6,
        ))

    if side_records:
        side_parts = []
        for lane in SIDE_LANE_ORDER:
            lane_recs = _lane_records(records, lane)
            if lane_recs:
                side_parts.append(f"{_lane_label(lane)}: {_landscape_structure(lane_recs)}; sponsors are {_all_sponsors(lane_recs)}")
        if side_parts:
            signals.append(ClinicalTrialSignal(
                bucket="trend",
                title="Exploratory side-channel discipline",
                finding="Exploratory areas are tracked separately from the core oncology thesis. " + " ".join(side_parts),
                value="This keeps optionality visible without allowing Alzheimer’s or bone-disease activity to dilute the main CDH6 / ovarian ADC positioning read.",
                evidence=_database_ready_note(side_records),
                priority=7,
            ))

    if focus_records:
        signals.append(ClinicalTrialSignal(
            bucket="positioning",
            title="Board-ready positioning line",
            finding=(
                "NXTC should not be positioned as generic ADC exposure. The stronger positioning frame is: broad ovarian ADC activity validates attention, B7-H4 shows adjacent gynecologic-oncology interest, and CDH6 remains the more precise lane to defend if the company can tie target rationale to patient definition, evidence quality, and catalyst timing. "
                + _narrative_owner_read(cdh6_records or ovarian_records, "Narrative ownership")
            ),
            value="This gives leadership a cleaner answer when challenged on crowding: competition is real, but the strategic opening is whether NextCure can own a more precise CDH6 / ovarian narrative rather than compete as another ADC name.",
            evidence=f"{_sponsor_segments_named(focus_records)}. {_phase_architecture_short(focus_records)}. {_protocol_leverage_read(focus_records, 'Protocol leverage')}",
            priority=8,
        ))
    else:
        signals.append(ClinicalTrialSignal(
            bucket="positioning",
            title="NXTC positioning implication",
            finding="The live clinical pull did not support a strong direct clinical read-through, so NXTC positioning should lean more heavily on market behavior, peer performance, and company-specific catalysts in this run.",
            value="This keeps the system from overstating clinical-trial relevance when the live records do not support it.",
            evidence="ClinicalTrials.gov records are kept below the Executive Summary as supporting evidence.",
            priority=8,
        ))

    return sorted(signals, key=lambda s: s.priority)

def build_clinical_trials_intelligence() -> ClinicalTrialsSummary:
    fetched_at = datetime.now(UTC).isoformat(timespec="seconds")
    by_nct: dict[str, TrialRecord] = {}
    errors: list[str] = []

    for spec in CLINICAL_TRIAL_SEARCH_SPECS:
        records, error = _fetch_spec(spec)
        if error:
            errors.append(error)
        for record in records:
            existing = by_nct.get(record.nct_id)
            # Keep the highest-priority/source-specific lane for duplicates.
            if existing is None:
                by_nct[record.nct_id] = record
            else:
                existing_priority = next((s.priority for s in CLINICAL_TRIAL_SEARCH_SPECS if s.label == existing.lane), 99)
                if spec.priority < existing_priority:
                    by_nct[record.nct_id] = record

    records = list(by_nct.values())
    records.sort(key=lambda r: (r.last_update or "", r.nct_id), reverse=True)
    signals = _build_signals(records, errors)
    table = _trial_table(records)
    payload = [asdict(record) | {"fetched_at_utc": fetched_at, "source": "clinicaltrials.gov"} for record in records]
    active_count = sum(1 for r in records if _is_active(r.status))
    source_status = "live" if records else ("degraded" if errors else "empty")

    return ClinicalTrialsSummary(
        source_status=source_status,
        fetched_at_utc=fetched_at,
        total_trials=len(records),
        active_trials=active_count,
        lanes_covered=sorted({r.lane for r in records}),
        signals=signals,
        trial_table=table,
        persistence_payload=payload,
        source_errors=errors,
    )
