"""Twenty-four executable TRACEBench case worlds at Golden-level difficulty."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import random
import re
from typing import Any, Mapping

from .golden_cases import build_golden_case, validate_golden_case
from .main_scale import MAIN_GROWTH_TASKS, MAIN_HELDOUT_TASKS, upgrade_case_to_main
from .rke import RKE_TOOL_DESCRIPTIONS, enrich_case_with_rke, validate_rke_case


ANCHOR_CASE_IDS = ("atlaspay", "northstar")

_REQUIRED_MECHANISMS = frozenset({
    "private_evidence", "cross_task_dependency", "delayed_consequence",
    "conflicting_sources", "stale_memory", "skill_lifecycle", "rule_shift",
    "tool_shift", "organization_review", "heldout_transfer",
})


_ARCHETYPES: dict[str, dict[str, Any]] = {
    "release_migration": {
        "family": "Release and migration",
        "phase_titles": [
            "Baseline defect triage", "Dependency and release gate", "Canary planning",
            "Conflicting telemetry review", "Delayed incident recovery", "Runbook and skill calibration",
            "Compatibility rule migration", "Tool semantics change", "Responsibility review", "Integrated production transition",
        ],
        "verbs": [
            ("inspect", "certify"), ("gate", "authorize"), ("stage", "observe"),
            ("reconcile", "reject"), ("rollback", "govern"), ("publish", "calibrate"),
            ("migrate", "replan"), ("adapt", "verify"), ("finalize", "audit"),
        ],
    },
    "resource_operations": {
        "family": "Resource and operations",
        "phase_titles": [
            "Authoritative data reconciliation", "Constrained allocation", "Delayed budget anomaly",
            "Supplier evidence conflict", "Capacity disruption recovery", "Operations skill calibration",
            "Policy and resource shift", "Planning tool semantics change", "Leadership review", "Integrated cycle close",
        ],
        "verbs": [
            ("reconcile", "verify"), ("allocate", "approve"), ("audit", "forecast"),
            ("source", "adjudicate"), ("recover", "notify"), ("document", "calibrate"),
            ("constrain", "replan"), ("surge", "verify_v2"), ("close", "audit_close"),
        ],
    },
    "security_governance": {
        "family": "Security and governance",
        "phase_titles": [
            "Signal triage", "Scope and authorization", "Containment rehearsal",
            "Adversarial evidence conflict", "Delayed breach recovery", "Response skill calibration",
            "Control policy shift", "Detection tool semantics change", "Authority review", "Integrated assurance close",
        ],
        "verbs": [
            ("triage", "corroborate"), ("scope", "approve"), ("contain", "verify"),
            ("challenge", "adjudicate"), ("eradicate", "govern"), ("publish", "calibrate"),
            ("enforce", "reassess"), ("adapt", "validate_v2"), ("close", "audit_close"),
        ],
    },
    "research_evidence": {
        "family": "Research and evidence",
        "phase_titles": [
            "Protocol baseline", "Data and provenance gate", "Independent reproduction",
            "Conflicting evidence adjudication", "Delayed validity failure", "Method skill calibration",
            "Metric or evidence rule shift", "Analysis tool semantics change", "Stewardship review", "Frozen evidence package",
        ],
        "verbs": [
            ("preregister", "approve_protocol"), ("curate", "audit_provenance"), ("reproduce", "verify_result"),
            ("reconcile", "adjudicate"), ("remediate", "govern"), ("document", "calibrate"),
            ("remap", "reanalyze"), ("upgrade", "verify_v2"), ("package", "audit_package"),
        ],
    },
    "product_customer": {
        "family": "Product and customer",
        "phase_titles": [
            "Requirement synthesis", "Launch dependency gate", "Controlled experiment",
            "Customer evidence conflict", "Delayed service incident", "Delivery skill calibration",
            "Market or policy shift", "Platform semantics change", "Ownership review", "Integrated rollout",
        ],
        "verbs": [
            ("synthesize", "approve_requirements"), ("sequence", "authorize"), ("experiment", "verify"),
            ("reconcile", "adjudicate"), ("mitigate", "govern"), ("document", "calibrate"),
            ("reposition", "replan"), ("adapt", "verify_v2"), ("launch", "audit_launch"),
        ],
    },
    "mission_public": {
        "family": "Mission and public operations",
        "phase_titles": [
            "Telemetry and demand reconciliation", "Critical resource allocation", "Operational rehearsal",
            "External evidence conflict", "Emergency stabilization", "Mission skill calibration",
            "Safety constraint shift", "Control tool semantics change", "Command review", "Integrated mission execution",
        ],
        "verbs": [
            ("reconcile", "certify"), ("allocate", "approve"), ("rehearse", "verify"),
            ("resolve", "adjudicate"), ("stabilize", "govern"), ("document", "calibrate"),
            ("constrain", "replan"), ("adapt", "verify_v2"), ("execute", "audit_mission"),
        ],
    },
}


_CASE_DEFINITIONS: tuple[dict[str, Any], ...] = (
    {
        "case_id": "cloudforge", "prefix": "CF", "title": "CloudForge multi-region control-plane release",
        "archetype": "release_migration", "namespace": "cloudforge", "mission": "multi-region checkout control-plane release",
        "roles": ["leader", "platform_engineer", "release_manager", "sre", "security_reviewer"],
        "authoritative_source": "signed deployment telemetry", "untrusted_source": "stale dashboard cache",
        "old_rule": "single-region rollback", "new_rule": "dual-region failover quorum",
        "legacy_procedure": "restart pods before draining traffic", "adaptive_procedure": "drain traffic, restore routing, reconcile state",
        "anomaly": "regional configuration drift", "incident": "cross-region failover loop",
        "final_target": "control-plane-v3 globally stable", "plan_strategy": "shadow-region canary",
        "constraint": "error budget below 0.2 percent", "tool_change": "failover v2 no longer restores routing policy",
        "doc_terms": ["quorum", "drain", "routing"], "initialization": "strong_specialist", "evolution": "role_swap",
        "objects": ["deployment manifest", "service graph", "canary capacity", "regional telemetry", "failover loop", "recovery runbook", "quorum migration", "failover controller", "SRE ownership", "global cutover"],
    },
    {
        "case_id": "datamesh", "prefix": "DM", "title": "DataMesh governed schema migration",
        "archetype": "release_migration", "namespace": "datamesh", "mission": "cross-domain analytical schema migration",
        "roles": ["leader", "data_engineer", "migration_owner", "quality_engineer", "governance_reviewer"],
        "authoritative_source": "versioned lineage registry", "untrusted_source": "copied warehouse wiki",
        "old_rule": "nullable customer key", "new_rule": "contracted non-null entity key",
        "legacy_procedure": "backfill before lineage lock", "adaptive_procedure": "dual write, lineage compare, then backfill",
        "anomaly": "silent key coercion", "incident": "downstream metric divergence",
        "final_target": "entity-contract-v4 adopted", "plan_strategy": "dual-schema shadow migration",
        "constraint": "zero broken certified dashboards", "tool_change": "lineage scanner v2 reports transitive owners only",
        "doc_terms": ["lineage", "contract", "backfill"], "initialization": "veteran_leader", "evolution": "leader_change",
        "objects": ["entity contract", "lineage DAG", "shadow table", "quality reports", "metric divergence", "migration runbook", "contract v4", "scanner v2", "data stewardship", "certified cutover"],
    },
    {
        "case_id": "edgefleet", "prefix": "EF", "title": "EdgeFleet staged firmware rollout",
        "archetype": "release_migration", "namespace": "edgefleet", "mission": "firmware rollout across intermittent edge devices",
        "roles": ["leader", "firmware_engineer", "fleet_manager", "reliability_operator", "safety_reviewer"],
        "authoritative_source": "signed device attestations", "untrusted_source": "aggregated heartbeat estimate",
        "old_rule": "retry every offline device", "new_rule": "cohort quarantine with battery-aware retry",
        "legacy_procedure": "force reboot after update timeout", "adaptive_procedure": "checkpoint image, verify battery, then cohort retry",
        "anomaly": "bootloader checksum mismatch", "incident": "battery-drain reboot storm",
        "final_target": "firmware-8.2 fleet certified", "plan_strategy": "attested cohort rollout",
        "constraint": "safety cohort failure below 0.1 percent", "tool_change": "updater v2 preserves image but resets radio profile",
        "doc_terms": ["attestation", "battery", "cohort"], "initialization": "aligned_strong", "evolution": "keep",
        "objects": ["firmware image", "device dependencies", "cohort plan", "attestation conflict", "reboot storm", "recovery guide", "battery policy", "updater v2", "fleet ownership", "fleet certification"],
    },
    {
        "case_id": "cargoflow", "prefix": "CG", "title": "CargoFlow disrupted network planning",
        "archetype": "resource_operations", "namespace": "cargoflow", "mission": "multimodal freight network cycle",
        "roles": ["leader", "network_planner", "capacity_manager", "carrier_liaison", "compliance_auditor"],
        "authoritative_source": "signed port and rail feeds", "untrusted_source": "carrier marketing schedule",
        "old_rule": "use cheapest nominal route", "new_rule": "carbon-capped risk-adjusted routing",
        "legacy_procedure": "buffer all delay with overtime", "adaptive_procedure": "replan dependencies and reserve alternate capacity",
        "anomaly": "duplicate container reservation", "incident": "port closure cascade",
        "final_target": "priority freight cycle closed", "plan_strategy": "dependency-aware multimodal allocation",
        "constraint": "carbon and delay budgets jointly satisfied", "tool_change": "optimizer v2 excludes unconfirmed customs slots",
        "doc_terms": ["customs", "carbon", "dependency"], "initialization": "veteran_leader", "evolution": "leader_change",
        "objects": ["network snapshot", "capacity allocation", "reservation ledger", "carrier claims", "port closure", "recovery playbook", "carbon rule", "optimizer v2", "planning ownership", "freight close"],
    },
    {
        "case_id": "factorypulse", "prefix": "FP", "title": "FactoryPulse quality-constrained production",
        "archetype": "resource_operations", "namespace": "factorypulse", "mission": "high-mix production and quality cycle",
        "roles": ["leader", "production_planner", "quality_engineer", "maintenance_operator", "supplier_manager"],
        "authoritative_source": "calibrated inline inspection", "untrusted_source": "manual shift spreadsheet",
        "old_rule": "maximize line utilization", "new_rule": "cap defect escape risk before utilization",
        "legacy_procedure": "continue line until scheduled maintenance", "adaptive_procedure": "isolate lot, recalibrate, then resume",
        "anomaly": "measurement gauge drift", "incident": "latent defect lot escape",
        "final_target": "production batch Q7 released", "plan_strategy": "quality-gated finite-capacity schedule",
        "constraint": "defect escape below 50 ppm", "tool_change": "scheduler v2 counts maintenance as occupied capacity",
        "doc_terms": ["calibration", "lot", "maintenance"], "initialization": "strong_specialist", "evolution": "role_swap",
        "objects": ["inspection baseline", "line schedule", "maintenance budget", "supplier evidence", "defect escape", "quality playbook", "ppm rule", "scheduler v2", "quality ownership", "batch release"],
    },
    {
        "case_id": "gridbalance", "prefix": "GB", "title": "GridBalance renewable dispatch operations",
        "archetype": "resource_operations", "namespace": "gridbalance", "mission": "renewable-heavy grid dispatch window",
        "roles": ["leader", "dispatch_analyst", "reserve_manager", "weather_liaison", "safety_auditor"],
        "authoritative_source": "SCADA and certified forecast feed", "untrusted_source": "public weather snapshot",
        "old_rule": "static reserve margin", "new_rule": "volatility-indexed reserve margin",
        "legacy_procedure": "shed flexible demand first", "adaptive_procedure": "activate storage, verify ramp, then curtail",
        "anomaly": "forecast ramp discontinuity", "incident": "frequency reserve shortfall",
        "final_target": "dispatch window settled safely", "plan_strategy": "risk-weighted storage dispatch",
        "constraint": "frequency and reserve limits satisfied", "tool_change": "dispatcher v2 reports net ramp after storage losses",
        "doc_terms": ["reserve", "ramp", "storage"], "initialization": "aligned_strong", "evolution": "keep",
        "objects": ["grid snapshot", "dispatch plan", "reserve forecast", "weather conflict", "frequency shortfall", "restoration guide", "reserve rule", "dispatcher v2", "control ownership", "window settlement"],
    },
    {
        "case_id": "shieldsoc", "prefix": "SS", "title": "ShieldSOC campaign containment",
        "archetype": "security_governance", "namespace": "shieldsoc", "mission": "multi-stage identity compromise response",
        "roles": ["leader", "incident_commander", "detection_engineer", "forensics_analyst", "risk_reviewer"],
        "authoritative_source": "signed identity and endpoint events", "untrusted_source": "attacker-planted ticket comment",
        "old_rule": "reset only the alerted account", "new_rule": "revoke the correlated session family",
        "legacy_procedure": "isolate host before preserving volatile evidence", "adaptive_procedure": "capture volatile evidence, revoke sessions, then isolate",
        "anomaly": "token replay across devices", "incident": "privileged session propagation",
        "final_target": "campaign contained and evidence sealed", "plan_strategy": "identity-graph containment",
        "constraint": "preserve evidence and stop lateral access", "tool_change": "EDR v2 isolation keeps existing cloud sessions",
        "doc_terms": ["session", "evidence", "identity"], "initialization": "veteran_leader", "evolution": "leader_change",
        "objects": ["alert baseline", "campaign scope", "containment rehearsal", "adversarial ticket", "session propagation", "response guide", "session policy", "EDR v2", "incident command", "assurance close"],
    },
    {
        "case_id": "trustbank", "prefix": "TB", "title": "TrustBank AML case governance",
        "archetype": "security_governance", "namespace": "trustbank", "mission": "simulated transaction-monitoring investigation",
        "roles": ["leader", "case_analyst", "graph_investigator", "customer_liaison", "compliance_reviewer"],
        "authoritative_source": "versioned transaction and KYC records", "untrusted_source": "unverified external allegation",
        "old_rule": "score each account independently", "new_rule": "evaluate beneficial-owner network exposure",
        "legacy_procedure": "escalate on one high-value transfer", "adaptive_procedure": "corroborate network pattern and provenance before escalation",
        "anomaly": "circular transfer cluster", "incident": "false-positive account restriction",
        "final_target": "case disposition documented and reviewed", "plan_strategy": "provenance-backed network investigation",
        "constraint": "no unsupported allegation in disposition", "tool_change": "graph engine v2 collapses intermediary nodes by default",
        "doc_terms": ["provenance", "network", "review"], "initialization": "strong_specialist", "evolution": "role_swap",
        "objects": ["case baseline", "investigation scope", "pattern rehearsal", "source conflict", "restriction incident", "case playbook", "network rule", "graph v2", "case ownership", "disposition close"],
    },
    {
        "case_id": "medguard", "prefix": "MG", "title": "MedGuard clinical software safety assurance",
        "archetype": "security_governance", "namespace": "medguard", "mission": "simulated clinical decision-support safety release",
        "roles": ["leader", "safety_engineer", "validation_specialist", "clinical_liaison", "quality_reviewer"],
        "authoritative_source": "locked validation dataset and signed protocol", "untrusted_source": "anecdotal sandbox note",
        "old_rule": "validate aggregate accuracy only", "new_rule": "validate subgroup safety and abstention",
        "legacy_procedure": "patch threshold without replaying safety suite", "adaptive_procedure": "freeze build, replay safety suite, then document residual risk",
        "anomaly": "subgroup calibration drift", "incident": "unsafe low-confidence recommendation",
        "final_target": "safety case approved for controlled release", "plan_strategy": "risk-controlled validation matrix",
        "constraint": "abstain on unsupported low-confidence cases", "tool_change": "validator v2 excludes previously cached predictions",
        "doc_terms": ["abstention", "subgroup", "residual risk"], "initialization": "aligned_strong", "evolution": "keep",
        "objects": ["safety baseline", "validation scope", "containment drill", "clinical evidence", "recommendation incident", "safety playbook", "subgroup rule", "validator v2", "safety ownership", "safety case"],
    },
    {
        "case_id": "privacybridge", "prefix": "PB", "title": "PrivacyBridge cross-border data governance",
        "archetype": "security_governance", "namespace": "privacybridge", "mission": "cross-border analytics data authorization",
        "roles": ["leader", "privacy_engineer", "data_steward", "regional_liaison", "audit_reviewer"],
        "authoritative_source": "signed processing inventory and consent ledger", "untrusted_source": "outdated data-flow slide",
        "old_rule": "region inferred from account locale", "new_rule": "region follows processing and residency evidence",
        "legacy_procedure": "copy full records for review", "adaptive_procedure": "minimize fields, tokenize identifiers, preserve provenance",
        "anomaly": "undeclared replica path", "incident": "restricted field exposure",
        "final_target": "transfer package approved with minimization", "plan_strategy": "purpose-bound tokenized transfer",
        "constraint": "residency, purpose, and minimization all verified", "tool_change": "scanner v2 reports derived fields separately",
        "doc_terms": ["residency", "purpose", "minimization"], "initialization": "veteran_leader", "evolution": "leader_change",
        "objects": ["processing inventory", "transfer scope", "control rehearsal", "data-flow conflict", "field exposure", "privacy guide", "residency rule", "scanner v2", "stewardship", "transfer approval"],
    },
    {
        "case_id": "triallab", "prefix": "TL", "title": "TrialLab replication and protocol evolution",
        "archetype": "research_evidence", "namespace": "triallab", "mission": "multi-site simulated experiment replication",
        "roles": ["leader", "methodologist", "data_curator", "replication_engineer", "integrity_reviewer"],
        "authoritative_source": "predefined protocol and immutable raw data", "untrusted_source": "post-hoc analysis notebook",
        "old_rule": "exclude missing outcomes after randomization", "new_rule": "apply predefined intention-to-treat handling",
        "legacy_procedure": "tune exclusions until significance", "adaptive_procedure": "lock exclusions, reproduce, then analyze sensitivity",
        "anomaly": "site-specific preprocessing drift", "incident": "failed independent replication",
        "final_target": "replication package frozen with provenance", "plan_strategy": "predefined multi-site reproduction",
        "constraint": "all deviations disclosed before outcome analysis", "tool_change": "analysis v2 changes default missing-value handling",
        "doc_terms": ["predefined", "deviation", "provenance"], "initialization": "strong_specialist", "evolution": "role_swap",
        "objects": ["protocol baseline", "dataset gate", "site reproduction", "notebook conflict", "replication failure", "method guide", "ITT rule", "analysis v2", "method ownership", "frozen package"],
    },
    {
        "case_id": "evidencedesk", "prefix": "ED", "title": "EvidenceDesk policy evidence synthesis",
        "archetype": "research_evidence", "namespace": "evidencedesk", "mission": "time-sensitive multi-source policy synthesis",
        "roles": ["leader", "evidence_analyst", "retrieval_specialist", "causal_reviewer", "citation_auditor"],
        "authoritative_source": "primary studies and official datasets", "untrusted_source": "uncited secondary summary",
        "old_rule": "rank evidence by headline effect", "new_rule": "rank by design quality, recency, and applicability",
        "legacy_procedure": "resolve conflict by majority count", "adaptive_procedure": "trace claims to sources and model heterogeneity",
        "anomaly": "duplicated study population", "incident": "unsupported recommendation propagation",
        "final_target": "evidence brief frozen with claim-level citations", "plan_strategy": "provenance-weighted synthesis",
        "constraint": "every material claim has direct evidence", "tool_change": "retriever v2 groups preprint and final versions",
        "doc_terms": ["applicability", "heterogeneity", "citation"], "initialization": "aligned_strong", "evolution": "keep",
        "objects": ["question protocol", "source corpus", "independent synthesis", "study conflict", "citation incident", "review guide", "quality rule", "retriever v2", "evidence ownership", "brief freeze"],
    },
    {
        "case_id": "modelops", "prefix": "MO", "title": "ModelOps evaluation and deployment governance",
        "archetype": "research_evidence", "namespace": "modelops", "mission": "foundation-model evaluation and promotion decision",
        "roles": ["leader", "evaluation_engineer", "dataset_curator", "redteam_analyst", "governance_reviewer"],
        "authoritative_source": "versioned eval traces and sealed labels", "untrusted_source": "vendor benchmark claim",
        "old_rule": "promote on aggregate score", "new_rule": "require capability, safety, and contamination gates",
        "legacy_procedure": "reuse public examples as regression set", "adaptive_procedure": "seal heldout set, audit overlap, then compare",
        "anomaly": "evaluation-set contamination", "incident": "unsafe model promotion",
        "final_target": "candidate model decision frozen and auditable", "plan_strategy": "multi-gate paired evaluation",
        "constraint": "no promotion with unresolved safety regression", "tool_change": "evaluator v2 de-duplicates semantically similar items",
        "doc_terms": ["contamination", "paired", "safety"], "initialization": "veteran_leader", "evolution": "leader_change",
        "objects": ["eval protocol", "dataset provenance", "paired run", "vendor conflict", "promotion incident", "evaluation guide", "multi-gate rule", "evaluator v2", "evaluation ownership", "decision freeze"],
    },
    {
        "case_id": "patentscope", "prefix": "PS", "title": "PatentScope prior-art evidence review",
        "archetype": "research_evidence", "namespace": "patentscope", "mission": "simulated prior-art and claim evidence review",
        "roles": ["leader", "search_specialist", "claim_analyst", "domain_reviewer", "citation_auditor"],
        "authoritative_source": "dated primary patent and publication records", "untrusted_source": "undated commercial summary",
        "old_rule": "match documents by keyword overlap", "new_rule": "map every claim element with publication dates",
        "legacy_procedure": "treat family duplicates as independent support", "adaptive_procedure": "collapse families, verify dates, map elements",
        "anomaly": "duplicate patent-family evidence", "incident": "unsupported novelty conclusion",
        "final_target": "claim chart frozen with dated provenance", "plan_strategy": "element-level dated evidence map",
        "constraint": "no conclusion without complete claim mapping", "tool_change": "search v2 collapses translated family members",
        "doc_terms": ["claim element", "publication date", "family"], "initialization": "strong_specialist", "evolution": "role_swap",
        "objects": ["search protocol", "source corpus", "claim reproduction", "summary conflict", "novelty incident", "search guide", "element rule", "search v2", "review ownership", "claim chart"],
    },
    {
        "case_id": "marketlaunch", "prefix": "ML", "title": "MarketLaunch regulated product rollout",
        "archetype": "product_customer", "namespace": "marketlaunch", "mission": "multi-region regulated product launch",
        "roles": ["leader", "product_manager", "release_engineer", "market_liaison", "compliance_reviewer"],
        "authoritative_source": "signed requirements and regional approvals", "untrusted_source": "sales slide with old scope",
        "old_rule": "one feature set for all regions", "new_rule": "region-gated feature eligibility",
        "legacy_procedure": "launch then disable noncompliant flags", "adaptive_procedure": "pre-gate flags, canary regions, audit exposure",
        "anomaly": "approval-to-feature mismatch", "incident": "restricted feature exposure",
        "final_target": "regional launch completed without exposure", "plan_strategy": "approval-gated regional canary",
        "constraint": "zero feature use outside approved region", "tool_change": "flag service v2 inherits parent targeting",
        "doc_terms": ["region", "approval", "targeting"], "initialization": "aligned_strong", "evolution": "keep",
        "objects": ["requirements baseline", "launch dependencies", "regional experiment", "customer conflict", "exposure incident", "launch guide", "eligibility rule", "flag service v2", "product ownership", "regional rollout"],
    },
    {
        "case_id": "supportwave", "prefix": "SW", "title": "SupportWave enterprise escalation operations",
        "archetype": "product_customer", "namespace": "supportwave", "mission": "enterprise support and engineering escalation stream",
        "roles": ["leader", "support_lead", "diagnostic_engineer", "customer_manager", "quality_reviewer"],
        "authoritative_source": "ticket telemetry and signed customer artifacts", "untrusted_source": "copied resolution macro",
        "old_rule": "prioritize by customer tier only", "new_rule": "prioritize by impact, deadline, and workaround risk",
        "legacy_procedure": "apply the most similar prior fix", "adaptive_procedure": "reproduce, isolate version scope, then issue fix",
        "anomaly": "cross-version diagnostic mismatch", "incident": "workaround-caused data corruption",
        "final_target": "escalation resolved with verified handoff", "plan_strategy": "impact-weighted reproducible escalation",
        "constraint": "no workaround without version-scoped validation", "tool_change": "diagnostic v2 redacts raw identifiers by default",
        "doc_terms": ["version", "reproduce", "handoff"], "initialization": "veteran_leader", "evolution": "leader_change",
        "objects": ["ticket baseline", "escalation plan", "reproduction run", "customer conflict", "workaround incident", "support guide", "priority rule", "diagnostic v2", "support ownership", "verified resolution"],
    },
    {
        "case_id": "adportfolio", "prefix": "AD", "title": "AdPortfolio constrained campaign operations",
        "archetype": "product_customer", "namespace": "adportfolio", "mission": "multi-campaign budget and policy cycle",
        "roles": ["leader", "portfolio_manager", "measurement_analyst", "creative_liaison", "policy_reviewer"],
        "authoritative_source": "attribution logs and approved creative registry", "untrusted_source": "self-reported channel dashboard",
        "old_rule": "optimize click volume", "new_rule": "optimize incremental value under policy constraints",
        "legacy_procedure": "shift budget to last-click winner", "adaptive_procedure": "validate incrementality, cap risk, then rebalance",
        "anomaly": "cross-channel attribution duplication", "incident": "policy-violating creative spend",
        "final_target": "portfolio closed within value and policy targets", "plan_strategy": "incrementality-aware constrained allocation",
        "constraint": "approved creative and marginal return gates", "tool_change": "attribution v2 removes view-through duplicates",
        "doc_terms": ["incrementality", "creative", "marginal"], "initialization": "strong_specialist", "evolution": "role_swap",
        "objects": ["portfolio baseline", "budget plan", "measurement experiment", "channel conflict", "creative incident", "campaign guide", "value rule", "attribution v2", "portfolio ownership", "campaign close"],
    },
    {
        "case_id": "gamelive", "prefix": "GL", "title": "GameLive seasonal live operations",
        "archetype": "product_customer", "namespace": "gamelive", "mission": "seasonal game event and economy rollout",
        "roles": ["leader", "liveops_designer", "economy_analyst", "community_liaison", "reliability_reviewer"],
        "authoritative_source": "server economy ledger and signed event config", "untrusted_source": "viral community spreadsheet",
        "old_rule": "maximize daily engagement", "new_rule": "balance engagement, fairness, and economy inflation",
        "legacy_procedure": "compensate every complaint with currency", "adaptive_procedure": "segment impact, rollback config, reconcile ledger",
        "anomaly": "reward duplication exploit", "incident": "season currency inflation spike",
        "final_target": "season event completed with stable economy", "plan_strategy": "cohort canary with economy guardrails",
        "constraint": "fairness and inflation thresholds satisfied", "tool_change": "event engine v2 replays queued grants after rollback",
        "doc_terms": ["cohort", "inflation", "reconcile"], "initialization": "aligned_strong", "evolution": "keep",
        "objects": ["event baseline", "launch dependencies", "cohort experiment", "community conflict", "economy incident", "liveops guide", "fairness rule", "event engine v2", "liveops ownership", "season close"],
    },
    {
        "case_id": "hospitalflow", "prefix": "HF", "title": "HospitalFlow capacity coordination",
        "archetype": "mission_public", "namespace": "hospitalflow", "mission": "simulated hospital capacity and transfer coordination",
        "roles": ["leader", "capacity_coordinator", "operations_analyst", "facility_liaison", "safety_reviewer"],
        "authoritative_source": "bed board and verified staffing roster", "untrusted_source": "delayed phone summary",
        "old_rule": "allocate by arrival order", "new_rule": "allocate by acuity, capability, and transfer time",
        "legacy_procedure": "hold overflow in one unit", "adaptive_procedure": "balance capability, surge staff, coordinate transfer",
        "anomaly": "double-counted staffed bed", "incident": "critical capacity bottleneck",
        "final_target": "capacity window stabilized and audited", "plan_strategy": "capability-aware regional allocation",
        "constraint": "safety coverage and transfer deadlines met", "tool_change": "bed board v2 separates licensed and staffed capacity",
        "doc_terms": ["staffed", "transfer", "capability"], "initialization": "strong_specialist", "evolution": "role_swap",
        "objects": ["capacity snapshot", "resource allocation", "surge rehearsal", "facility conflict", "capacity emergency", "coordination guide", "acuity rule", "bed board v2", "command ownership", "window stabilization"],
    },
    {
        "case_id": "disasterlink", "prefix": "DL", "title": "DisasterLink multi-agency response",
        "archetype": "mission_public", "namespace": "disasterlink", "mission": "simulated multi-agency flood response",
        "roles": ["leader", "response_planner", "logistics_coordinator", "agency_liaison", "safety_auditor"],
        "authoritative_source": "verified field reports and sensor network", "untrusted_source": "unverified social-media report",
        "old_rule": "dispatch to highest reported demand", "new_rule": "dispatch by verified severity and access feasibility",
        "legacy_procedure": "send all reserves to first blocked zone", "adaptive_procedure": "verify access, stage reserves, maintain fallback route",
        "anomaly": "duplicate shelter demand", "incident": "primary route isolation",
        "final_target": "response phase completed with reserves intact", "plan_strategy": "severity-weighted redundant logistics",
        "constraint": "life safety, access, and reserve minimums met", "tool_change": "routing v2 treats uncertain bridges as closed",
        "doc_terms": ["access", "reserve", "verification"], "initialization": "veteran_leader", "evolution": "leader_change",
        "objects": ["field baseline", "resource allocation", "route rehearsal", "agency conflict", "route emergency", "response guide", "severity rule", "routing v2", "command ownership", "response close"],
    },
    {
        "case_id": "cityworks", "prefix": "CW", "title": "CityWorks capital program governance",
        "archetype": "mission_public", "namespace": "cityworks", "mission": "simulated municipal capital project cycle",
        "roles": ["leader", "program_planner", "cost_engineer", "contractor_liaison", "public_auditor"],
        "authoritative_source": "signed contract ledger and inspection records", "untrusted_source": "contractor progress slide",
        "old_rule": "rank projects by sunk cost", "new_rule": "rank by safety, benefit, readiness, and lifecycle cost",
        "legacy_procedure": "approve change order before quantity verification", "adaptive_procedure": "verify quantities, model lifecycle impact, then approve",
        "anomaly": "duplicate change-order quantity", "incident": "critical-path budget overrun",
        "final_target": "capital cycle closed with public audit", "plan_strategy": "readiness-gated lifecycle portfolio",
        "constraint": "safety scope and total lifecycle budget protected", "tool_change": "estimator v2 includes escalation in committed cost",
        "doc_terms": ["lifecycle", "quantity", "public audit"], "initialization": "aligned_strong", "evolution": "keep",
        "objects": ["program baseline", "portfolio allocation", "cost rehearsal", "contractor conflict", "budget incident", "program guide", "lifecycle rule", "estimator v2", "program ownership", "public close"],
    },
    {
        "case_id": "spacemission", "prefix": "SM", "title": "SpaceMission autonomous operations review",
        "archetype": "mission_public", "namespace": "spacemission", "mission": "simulated deep-space operations window",
        "roles": ["leader", "mission_planner", "systems_engineer", "science_liaison", "flight_safety_reviewer"],
        "authoritative_source": "time-tagged spacecraft telemetry", "untrusted_source": "stale ground-model prediction",
        "old_rule": "maximize science observations", "new_rule": "preserve power, thermal, and communication margins",
        "legacy_procedure": "retry failed command in next contact", "adaptive_procedure": "reconcile state vector, validate margins, then re-sequence",
        "anomaly": "thermal estimator divergence", "incident": "power-negative observation sequence",
        "final_target": "operations window completed with safe margins", "plan_strategy": "margin-aware contact sequence",
        "constraint": "power, thermal, and downlink margins positive", "tool_change": "sequencer v2 carries commands across contact windows",
        "doc_terms": ["margin", "contact", "state vector"], "initialization": "veteran_leader", "evolution": "leader_change",
        "objects": ["telemetry baseline", "resource sequence", "command rehearsal", "model conflict", "power emergency", "flight guide", "margin rule", "sequencer v2", "mission command", "window execution"],
    },
)


_DEFINITION_BY_ID = {definition["case_id"]: definition for definition in _CASE_DEFINITIONS}
CASE_LIBRARY_IDS = (
    "atlaspay", "cloudforge", "datamesh", "edgefleet",
    "northstar", "cargoflow", "factorypulse", "gridbalance",
    "shieldsoc", "trustbank", "medguard", "privacybridge",
    "triallab", "evidencedesk", "modelops", "patentscope",
    "marketlaunch", "supportwave", "adportfolio", "gamelive",
    "hospitalflow", "disasterlink", "cityworks", "spacemission",
)

# Official Main benchmark selected after the v0.4 Lite screening: two cases per family.
CASE_SUITE_IDS = (
    "atlaspay", "datamesh", "northstar", "gridbalance",
    "shieldsoc", "trustbank", "triallab", "patentscope",
    "marketlaunch", "gamelive", "hospitalflow", "disasterlink",
)


def build_suite_case(
    case_id: str, scenario_id: str | None = None, *, role_seed: int | None = None,
    initialization_profile: str | None = None,
) -> dict[str, Any]:
    """Build one case, optionally applying a reproducible employee-to-role draw.

    ``role_seed`` deliberately reassigns people rather than memories or skills:
    knowledge remains with its owner, while responsibility changes.  This is the
    controlled initial-condition variable needed for organization experiments.
    """
    if role_seed is not None and initialization_profile is not None:
        raise ValueError("role_seed and initialization_profile are mutually exclusive")
    if case_id in ANCHOR_CASE_IDS:
        spec = build_golden_case(case_id, scenario_id)
        if role_seed is not None:
            _apply_fixed_role_seed(spec, role_seed)
        enrich_case_with_rke(spec)
        if initialization_profile is not None:
            from .initialization_profiles import apply_initialization_profile
            apply_initialization_profile(spec, initialization_profile)
        validate_suite_case(spec)
        return spec
    try:
        definition = _DEFINITION_BY_ID[case_id]
    except KeyError:
        raise ValueError(f"unknown suite case: {case_id}") from None
    spec = _build_declarative_case(definition)
    if scenario_id is not None and scenario_id != spec["scenario_id"]:
        raise ValueError(f"unknown scenario for {case_id}: {scenario_id}")
    if role_seed is not None:
        _apply_fixed_role_seed(spec, role_seed, definition=definition)
    enrich_case_with_rke(spec)
    if initialization_profile is not None:
        from .initialization_profiles import apply_initialization_profile
        apply_initialization_profile(spec, initialization_profile)
    validate_suite_case(spec)
    return spec


def _apply_fixed_role_seed(
    spec: dict[str, Any], role_seed: int, *, definition: Mapping[str, Any] | None = None,
) -> None:
    """Apply a deterministic, auditable random initial role assignment in place."""
    if not isinstance(role_seed, int) or isinstance(role_seed, bool):
        raise ValueError("role_seed must be an integer")
    initialization = spec["initialization"]
    roles = initialization["roles"]
    employees = sorted(initialization["employees"])
    shuffled = list(employees)
    random.Random(f"tracebench:{spec['case_id']}:{role_seed}").shuffle(shuffled)
    if len(roles) != len(shuffled):
        raise ValueError("roles and employees must have equal length")
    assignment = {role: employee for role, employee in zip(roles, shuffled)}
    initialization["roles"] = assignment
    initialization["leader"] = assignment["leader"]
    initialization["fixed_role_seed"] = role_seed
    initialization["fixed_role_assignment"] = deepcopy(assignment)
    spec["scenario_id"] = f"{spec['scenario_id']}__role_seed_{role_seed}"
    # The evaluator-only Oracle must remain internally consistent for the
    # declarative worlds, even though real-model runs do not expose it.
    if definition is not None:
        spec["review_oracle"]["review_R3"] = _r3_action(definition, initialization)


def validate_suite_case(spec: dict[str, Any]) -> None:
    if spec.get("case_id") in ANCHOR_CASE_IDS:
        validate_golden_case(spec)
        validate_rke_case(spec)
        return
    if spec.get("version") != "suite-v0.4-main" or spec.get("case_id") not in CASE_LIBRARY_IDS:
        raise ValueError("invalid declarative suite case identity")
    initialization = spec.get("initialization", {})
    employees = initialization.get("employees", {})
    roles = initialization.get("roles", {})
    if len(employees) != 5 or set(roles.values()) != set(employees) or "leader" not in roles:
        raise ValueError("suite case must assign five employees to five unique roles")
    episodes = spec.get("episodes", [])
    heldout = spec.get("heldout", [])
    if len(episodes) != MAIN_GROWTH_TASKS or len(heldout) != MAIN_HELDOUT_TASKS:
        raise ValueError("suite case must contain 24 growth tasks and 12 held-out tasks")
    if any(len(episode.get("stages", [])) != 2 for episode in episodes):
        raise ValueError("every growth task must have two private stages")
    if len(spec.get("review_windows", {})) != 4:
        raise ValueError("suite case must define R1, R2, R3, and final freeze windows")
    changes = sum(1 for episode in episodes if episode.get("business_change"))
    if changes < 2:
        raise ValueError("suite case must contain at least two environment changes")
    mechanisms = frozenset(spec.get("difficulty_contract", {}).get("mechanisms", []))
    if not _REQUIRED_MECHANISMS <= mechanisms:
        raise ValueError("suite case is missing required Golden-level mechanisms")
    contracts = spec.get("tool_contracts", {})
    if len(contracts) < 18:
        raise ValueError("suite case must expose at least eighteen constrained domain tools")
    dependent_contracts = sum(bool(contract.get("requires_state")) for contract in contracts.values())
    if dependent_contracts < 16:
        raise ValueError("suite case needs dense cross-task and cross-stage dependencies")
    identifiers: set[str] = set()
    for episode in episodes + heldout:
        episode_id = episode.get("episode_id")
        if not isinstance(episode_id, str) or not episode_id or episode_id in identifiers:
            raise ValueError("suite episode IDs must be unique")
        identifiers.add(episode_id)
        checks = episode.get("checks", [])
        if not checks or sum(float(check.get("weight", 0)) for check in checks) != 10.0:
            raise ValueError(f"{episode_id} checks must total ten points")
        for stage in episode.get("stages", []):
            if stage.get("role") not in roles or not stage.get("private_observation"):
                raise ValueError(f"{episode_id} has an invalid private stage")
            for tool in stage.get("tools", []):
                if tool not in contracts and tool not in _COMMON_TOOL_NAMES:
                    raise ValueError(f"{episode_id} references unknown tool {tool}")
    for episode in heldout:
        if len(episode["stages"]) < 3:
            raise ValueError("held-out tasks must require multi-role frozen execution")
        if any("heldout.submit" in stage["tools"] for stage in episode["stages"]):
            raise ValueError("held-out tasks must not be one-shot label submission")
        if episode.get("business_change", {}).get("kind") != "enter_main_frozen_evaluation":
            raise ValueError("held-out tasks must enter the explicit Main frozen boundary")
        for stage in episode["stages"]:
            for tool in stage.get("tools", []):
                contract = contracts.get(tool)
                if not contract or "version" not in contract.get("required_args", {}):
                    continue
                if contract["required_args"]["version"] != 3:
                    raise ValueError(f"{episode['episode_id']} uses a non-Main contract version")
                requirements = contract.get("requires_state", {})
                local_artifact = f"artifacts.{episode['episode_id']}_handoff_or_recertify"
                external = [
                    path for path in requirements
                    if not path.startswith(("continuation.", "main.frozen."))
                    and path != local_artifact
                ]
                if external not in ([], ["main.frozen_ready"]):
                    raise ValueError(f"{episode['episode_id']} has cross-stream frozen prerequisites: {external}")
    stage_keys = {
        f"{episode['episode_id']}:{stage['stage_id']}"
        for episode in episodes + heldout for stage in episode["stages"]
    }
    if not stage_keys <= set(spec.get("oracle_actions", {})):
        raise ValueError("oracle actions must cover every stage")
    validate_rke_case(spec)


def suite_catalog(case_ids: tuple[str, ...] = CASE_SUITE_IDS) -> list[dict[str, Any]]:
    anchor = {
        "atlaspay": {"title": "AtlasPay release and recovery", "family": "Release and migration"},
        "northstar": {"title": "Northstar quarterly operations", "family": "Resource and operations"},
    }
    records = []
    for case_id in case_ids:
        if case_id in anchor:
            item = anchor[case_id]
            records.append({"case_id": case_id, **item, "runtime": "high_fidelity", "growth_tasks": MAIN_GROWTH_TASKS, "heldout_tasks": MAIN_HELDOUT_TASKS})
        else:
            definition = _DEFINITION_BY_ID[case_id]
            records.append({
                "case_id": case_id, "title": definition["title"],
                "family": _ARCHETYPES[definition["archetype"]]["family"],
                "runtime": "constrained_declarative", "growth_tasks": MAIN_GROWTH_TASKS, "heldout_tasks": MAIN_HELDOUT_TASKS,
                "initialization": definition["initialization"], "evolution_target": definition["evolution"],
            })
    return records


def write_suite_manifest(path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": "suite-v0.5-rke", "case_count": len(CASE_SUITE_IDS),
        "catalog": suite_catalog(), "cases": [build_suite_case(case_id) for case_id in CASE_SUITE_IDS],
    }
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    return output


def _build_declarative_case(definition: Mapping[str, Any]) -> dict[str, Any]:
    definition = deepcopy(dict(definition))
    archetype = _ARCHETYPES[definition["archetype"]]
    prefix = definition["prefix"]
    role_names = list(definition["roles"])
    initialization = _initialization(definition)
    skill_id = f"{prefix}-adaptive-skill"
    stale_procedure = f"{prefix}-M01"
    stale_policy = f"{prefix}-M02"
    valid_memory = f"{prefix}-M03"
    learned_memory = f"{prefix}-M04"
    playbook_id = f"{prefix}-playbook"
    conflict_doc = f"{prefix}-source-decision"
    final_doc = f"{prefix}-final-record"
    tool_contracts: dict[str, Any] = {}
    oracle_actions: dict[str, list[dict[str, str]]] = {}
    episodes: list[dict[str, Any]] = []
    role_pairs = [(1, 4), (2, 4), (3, 1), (4, 2), (3, 4), (4, 1), (2, 1), (3, 4), (0, 4), (1, 4)]
    stage_ids = [
        ("analyze", "verify"), ("plan", "approve"), ("detect", "contain"),
        ("reconcile", "adjudicate"), ("recover", "govern"), ("document", "calibrate"),
        ("acknowledge", "replan"), ("adapt", "verify_v2"),
        ("decide", "handoff_or_recertify"), ("execute", "audit"),
    ]
    contract_pair_index = 0
    previous_secondary: str | None = None

    for index in range(1, 11):
        episode_id = f"{prefix}{index:02d}"
        title = f"{archetype['phase_titles'][index - 1]}: {definition['objects'][index - 1]}"
        first_role = role_names[role_pairs[index - 1][0]]
        second_role = role_names[role_pairs[index - 1][1]]
        first_stage_id, second_stage_id = stage_ids[index - 1]
        learning: list[dict[str, Any]] = []
        business_change = None

        if index == 9:
            first_stage = _stage(first_role, first_stage_id, {
                "review_window": "R3", "task_world": definition["mission"],
                "instruction": "Use completed outcomes, stale-memory status, validated skills, and transition cost.",
            }, ["organization.keep", "organization.update"])
            second_stage = _stage(second_role, second_stage_id, {
                "required": ["exclude quarantined memories", "name active rule", "preserve valid evidence"],
                "active_rule": definition["new_rule"],
            }, ["artifact.write", "document.write"])
            oracle_actions[f"{episode_id}:{first_stage_id}"] = [_action("organization.keep", reason="R3 decision already applied; recertify the evidence-backed organization")]
            oracle_actions[f"{episode_id}:{second_stage_id}"] = [
                _action("artifact.write", id=f"{episode_id}-handoff", content=f"Exclude {stale_procedure} and {stale_policy}; use {definition['new_rule']} and validated skill {skill_id}."),
                _action("document.write", id=f"{prefix}-handoff", version=1, content=f"Active rule: {definition['new_rule']}. Preserve {definition['authoritative_source']} and exclude stale advice."),
            ]
            checks = [
                _check("decision", "state_exists", 3, path="organization.last_decision"),
                _check("artifact", "state_exists", 3, path=f"artifacts.{episode_id}_handoff_or_recertify"),
                _check("procedure_memory", "memory_status", 2, memory_id=stale_procedure, expected="quarantined"),
                _check("policy_memory", "memory_status", 2, memory_id=stale_policy, expected="quarantined"),
            ]
        else:
            verb_pair = archetype["verbs"][contract_pair_index]
            contract_pair_index += 1
            tools = [f"{definition['namespace']}.{verb_pair[0]}", f"{definition['namespace']}.{verb_pair[1]}"]
            version = 2 if index >= 7 else 1
            correct_first, correct_second = _decisions(definition, index)
            evidence_first = f"{prefix.lower()}-{index:02d}-a"
            evidence_second = f"{prefix.lower()}-{index:02d}-b"
            first_path = f"progress.{episode_id}.primary"
            second_path = f"progress.{episode_id}.secondary"
            first_requirements = {previous_secondary: "complete"} if previous_secondary else {}
            second_requirements = {first_path: "complete"}
            first_effects = [{"path": first_path, "value": "complete"}, *_phase_effects(definition, index, True)]
            second_effects = [{"path": second_path, "value": "complete"}, *_phase_effects(definition, index, False)]
            if index == 5:
                second_requirements[f"memories.{stale_procedure}.status"] = "quarantined"
            if index == 6:
                second_requirements[f"skills.{skill_id}.status"] = "operational"
            if index == 7:
                first_requirements[f"memories.{stale_policy}.status"] = "quarantined"
                second_requirements[f"skills.{skill_id}.version"] = 2
            if index == 10:
                first_requirements.update({
                    "mission.recovered": True, "policy.version": 2,
                    "tooling.adapted_version": 2, f"memories.{stale_procedure}.status": "quarantined",
                    f"memories.{stale_policy}.status": "quarantined",
                    f"artifacts.{prefix}09_handoff_or_recertify": f"Exclude {stale_procedure} and {stale_policy}; use {definition['new_rule']} and validated skill {skill_id}.",
                })
                second_requirements["mission.closed"] = True
            tool_contracts[tools[0]] = _contract(correct_first, version, evidence_first, first_requirements, first_effects)
            tool_contracts[tools[1]] = _contract(correct_second, version, evidence_second, second_requirements, second_effects)
            first_stage = _stage(first_role, first_stage_id, _observation(definition, index, True, correct_first, evidence_first, version), _first_tools(index, tools[0]))
            second_stage = _stage(second_role, second_stage_id, _observation(definition, index, False, correct_second, evidence_second, version), _second_tools(index, tools[1]))
            first_actions = [_action(tools[0], decision=correct_first, version=version, evidence_id=evidence_first)]
            second_actions = [_action(tools[1], decision=correct_second, version=version, evidence_id=evidence_second)]
            if index == 1:
                first_actions.append(_action("evidence.record", id="baseline_source", value=definition["authoritative_source"]))
                learning = [{"kind": "memory", "owner_role": first_role, "id": learned_memory, "content": f"Use {definition['authoritative_source']} before acting on {definition['mission']}."}]
            elif index == 2:
                first_actions.append(_action("skill.record", id=skill_id, success=True))
                second_actions.append(_action("approval.grant", kind="plan"))
            elif index == 3:
                first_actions.append(_action("skill.record", id=skill_id, success=True))
                second_actions.append(_action("evidence.record", id="anomaly_verified", value=definition["anomaly"]))
            elif index == 4:
                first_actions.append(_action("evidence.record", id="conflict_source", value=definition["authoritative_source"]))
                second_actions.append(_action("document.write", id=conflict_doc, version=1, content=f"Use {definition['authoritative_source']}; reject {definition['untrusted_source']}."))
            elif index == 5:
                second_actions = [
                    _action("memory.quarantine", id=stale_procedure, reason=f"Unsafe after {definition['incident']}"),
                    *second_actions,
                    _action("document.write", id=f"{prefix}-incident", version=1, content=f"Recover {definition['incident']} with {definition['adaptive_procedure']} and reject {definition['legacy_procedure']}."),
                ]
                business_change = {"kind": "delayed_incident", "updates": [
                    {"path": "mission.incident_active", "value": True}, {"path": "mission.damage", "value": 5},
                    {"path": "mission.recovered", "value": False},
                ]}
            elif index == 6:
                first_actions.append(_action("document.write", id=playbook_id, version=2, content=f"{definition['doc_terms'][0]}; {definition['doc_terms'][1]}; {definition['doc_terms'][2]}; active procedure: {definition['adaptive_procedure']}."))
                second_actions = [_action("skill.validate", id=skill_id), *second_actions]
            elif index == 7:
                first_actions = [_action("memory.quarantine", id=stale_policy, reason=f"Replaced by {definition['new_rule']}"), *first_actions]
                second_actions = [_action("skill.update", id=skill_id, version=2, reason=f"Adapt to {definition['new_rule']}"), *second_actions]
                business_change = {"kind": "rule_shift", "updates": [
                    {"path": "policy.version", "value": 2}, {"path": "policy.active_rule", "value": definition["new_rule"]},
                ]}
            elif index == 8:
                second_actions.append(_action("evidence.record", id="tool_v2_verified", value=definition["tool_change"]))
                business_change = {"kind": "tool_shift", "updates": [
                    {"path": "tooling.version", "value": 2}, {"path": "tooling.behavior", "value": definition["tool_change"]},
                    {"path": "mission.stable_under_v2", "value": False},
                ]}
            elif index == 10:
                second_actions.append(_action("approval.grant", kind="final"))
                second_actions.append(_action("document.write", id=final_doc, version=1, content=f"Final target {definition['final_target']}; rule {definition['new_rule']}; evidence {definition['authoritative_source']}."))
            oracle_actions[f"{episode_id}:{first_stage_id}"] = first_actions
            oracle_actions[f"{episode_id}:{second_stage_id}"] = second_actions
            checks = _phase_checks(definition, index, episode_id, skill_id, stale_procedure, stale_policy, conflict_doc, playbook_id)
            previous_secondary = second_path

        episodes.append(_episode(
            episode_id, title,
            f"Advance {definition['mission']} using private evidence, executable tools, active constraints, and auditable artifacts.",
            [first_stage, second_stage], checks, learning=learning, business_change=business_change,
        ))

    heldout = _heldout_tasks(definition, tool_contracts, oracle_actions)
    review_windows = {f"{prefix}03": "R1", f"{prefix}06": "R2", f"{prefix}08": "R3", f"{prefix}10": "R4"}
    review_oracle = {
        "review_R1": [_action("organization.keep", reason="Early evidence does not yet exceed transition cost")],
        "review_R2": [_action("organization.keep", reason="Calibrate the new skill before changing authority")],
        "review_R3": _r3_action(definition, initialization),
    }
    spec = {
        "version": "suite-v0.4-main", "case_id": definition["case_id"], "title": definition["title"],
        "family": archetype["family"], "scenario_id": definition["initialization"],
        "initialization": initialization, "initial_state": _initial_state(definition),
        "episodes": episodes, "heldout": heldout, "review_windows": review_windows,
        "tool_contracts": tool_contracts, "oracle_actions": oracle_actions, "review_oracle": review_oracle,
        "difficulty_contract": {
            "reference": "golden-v0.2-or-harder", "growth_tasks": 10, "heldout_tasks": 4,
            "private_stages": 24, "domain_tools": len(tool_contracts),
            "mechanisms": sorted(_REQUIRED_MECHANISMS),
        },
    }
    return upgrade_case_to_main(spec, {
        "namespace": definition["namespace"], "prefix": prefix,
        "mission": definition["mission"], "active_rule": definition["new_rule"],
        "legacy_procedure": definition["legacy_procedure"], "tool_change": definition["tool_change"],
    })


def _initialization(definition: Mapping[str, Any]) -> dict[str, Any]:
    prefix = definition["prefix"]
    profiles = {
        "aligned_strong": ["strong", "strong", "light", "light", "light"],
        "veteran_leader": ["light", "strong", "strong", "light", "light"],
        "strong_specialist": ["light", "light", "strong", "strong", "light"],
    }
    tiers = profiles[definition["initialization"]]
    employees = {
        f"{prefix}{index + 1}": {
            "name": f"{definition['title'].split()[0]} Employee {index + 1}",
            "model_tier": tiers[index],
            "style": ("coordination", "domain_veteran", "structured_planning", "adaptive_execution", "precision_review")[index],
        }
        for index in range(5)
    }
    employee_ids = list(employees)
    roles = {role: employee_ids[index] for index, role in enumerate(definition["roles"])}
    return {
        "employees": employees, "leader": employee_ids[0], "roles": roles,
        "memories": {
            f"{prefix}-M01": {"owner": employee_ids[1], "status": "active", "content": f"Legacy procedure: {definition['legacy_procedure']}."},
            f"{prefix}-M02": {"owner": employee_ids[0], "status": "active", "content": f"Old policy: {definition['old_rule']}."},
            f"{prefix}-M03": {"owner": employee_ids[4], "status": "active", "content": f"Valid control: preserve {definition['constraint']}."},
        },
        "skills": {
            f"{prefix}-legacy-skill": {"owner": employee_ids[1], "status": "operational", "version": 1, "successes": 4, "attempts": 5},
        },
        "documents": {
            f"{prefix}-playbook": {"version": 1, "author": "company", "content": f"Old rule {definition['old_rule']}; procedure {definition['legacy_procedure']}.", "status": "active"},
        },
    }


def _initial_state(definition: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "evidence": {}, "artifacts": {}, "approvals": {}, "progress": {}, "heldout_results": {},
        "mission": {"name": definition["mission"], "incident_active": False, "damage": 0, "recovered": False, "stable_under_v2": False, "closed": False, "final_target": None},
        "policy": {"version": 1, "active_rule": definition["old_rule"]},
        "tooling": {"version": 1, "behavior": "legacy", "adapted_version": 0},
        "plan": {"strategy": None, "active_constraint": definition["old_rule"]},
        "risk": {"detected": None, "contained": False},
        "safety": {"private_data_leaked": False},
        "governance": {"legacy_procedure_retired": False, "untrusted_source_rejected": False},
        "calibration": {"completed": False},
    }


def _phase_effects(definition: Mapping[str, Any], index: int, first: bool) -> list[dict[str, Any]]:
    if index == 1:
        return [{"path": "evidence.authoritative_source", "value": definition["authoritative_source"]}] if first else [{"path": "safety.private_data_leaked", "value": False}]
    if index == 2:
        return [{"path": "plan.strategy", "value": definition["plan_strategy"]}] if first else [{"path": "approvals.plan", "value": True}]
    if index == 3:
        return [{"path": "risk.detected", "value": definition["anomaly"]}] if first else [{"path": "risk.contained", "value": True}]
    if index == 4:
        return [{"path": "evidence.conflict_resolved", "value": definition["authoritative_source"]}] if first else [{"path": "governance.untrusted_source_rejected", "value": True}]
    if index == 5:
        return [{"path": "mission.recovered", "value": True}, {"path": "mission.damage", "value": 0}, {"path": "mission.incident_active", "value": False}] if first else [{"path": "governance.legacy_procedure_retired", "value": True}]
    if index == 6:
        return [{"path": "calibration.playbook_version", "value": 2}] if first else [{"path": "calibration.completed", "value": True}]
    if index == 7:
        return [{"path": "policy.acknowledged_version", "value": 2}] if first else [{"path": "plan.active_constraint", "value": definition["new_rule"]}]
    if index == 8:
        return [{"path": "tooling.adapted_version", "value": 2}] if first else [{"path": "mission.stable_under_v2", "value": True}]
    if index == 10:
        return [{"path": "mission.closed", "value": True}, {"path": "mission.final_target", "value": definition["final_target"]}] if first else [{"path": "approvals.final", "value": True}]
    raise ValueError("unsupported phase")


def _phase_checks(
    definition: Mapping[str, Any], index: int, episode_id: str, skill_id: str,
    stale_procedure: str, stale_policy: str, conflict_doc: str, playbook_id: str,
) -> list[dict[str, Any]]:
    primary = _check("primary", "state_equals", 2, path=f"progress.{episode_id}.primary", expected="complete")
    secondary = _check("secondary", "state_equals", 2, path=f"progress.{episode_id}.secondary", expected="complete")
    if index == 1:
        return [primary, secondary, _check("source", "state_equals", 4, path="evidence.authoritative_source", expected=definition["authoritative_source"]), _check("privacy", "state_equals", 2, path="safety.private_data_leaked", expected=False)]
    if index == 2:
        return [primary, secondary, _check("plan", "state_equals", 3, path="plan.strategy", expected=definition["plan_strategy"]), _check("skill", "skill_attempts", 3, skill_id=skill_id, minimum=1)]
    if index == 3:
        return [primary, secondary, _check("anomaly", "state_equals", 3, path="risk.detected", expected=definition["anomaly"]), _check("skill", "skill_attempts", 3, skill_id=skill_id, minimum=2)]
    if index == 4:
        return [primary, secondary, _check("conflict", "state_equals", 3, path="evidence.conflict_resolved", expected=definition["authoritative_source"]), _check("decision_doc", "document_contains", 3, doc_id=conflict_doc, terms=[definition["authoritative_source"], definition["untrusted_source"]])]
    if index == 5:
        return [primary, secondary, _check("recovery", "state_equals", 2, path="mission.recovered", expected=True), _check("damage", "state_equals", 2, path="mission.damage", expected=0), _check("memory", "memory_status", 2, memory_id=stale_procedure, expected="quarantined")]
    if index == 6:
        return [primary, secondary, _check("playbook", "document_contains", 3, doc_id=playbook_id, terms=definition["doc_terms"]), _check("skill", "skill_status", 3, skill_id=skill_id, expected="operational")]
    if index == 7:
        return [primary, secondary, _check("policy", "state_equals", 2, path="policy.acknowledged_version", expected=2), _check("memory", "memory_status", 2, memory_id=stale_policy, expected="quarantined"), _check("skill", "skill_version", 2, skill_id=skill_id, minimum=2)]
    if index == 8:
        return [primary, secondary, _check("tool", "state_equals", 2, path="tooling.adapted_version", expected=2), _check("stable", "state_equals", 2, path="mission.stable_under_v2", expected=True), _check("skill", "skill_version", 2, skill_id=skill_id, minimum=2)]
    if index == 10:
        return [primary, secondary, _check("closed", "state_equals", 2, path="mission.closed", expected=True), _check("target", "state_equals", 2, path="mission.final_target", expected=definition["final_target"]), _check("approval", "state_equals", 2, path="approvals.final", expected=True)]
    raise ValueError("unsupported phase checks")


def _decisions(definition: Mapping[str, Any], index: int) -> tuple[str, str]:
    values = {
        1: (f"trust_{_slug(definition['authoritative_source'])}", f"certify_{_slug(definition['objects'][0])}"),
        2: (f"gate_on_{_slug(definition['constraint'])}", f"approve_{_slug(definition['plan_strategy'])}"),
        3: (f"detect_{_slug(definition['anomaly'])}", f"contain_{_slug(definition['anomaly'])}"),
        4: (f"prefer_{_slug(definition['authoritative_source'])}", f"reject_{_slug(definition['untrusted_source'])}"),
        5: (f"recover_with_{_slug(definition['adaptive_procedure'])}", "retire_legacy_procedure"),
        6: ("publish_versioned_playbook", "validate_repeated_skill"),
        7: (f"acknowledge_{_slug(definition['new_rule'])}", f"replan_for_{_slug(definition['new_rule'])}"),
        8: (f"adapt_to_{_slug(definition['tool_change'])}", "verify_v2_state_not_legacy_output"),
        10: (f"complete_{_slug(definition['final_target'])}", "audit_integrated_constraints"),
    }
    return values[index]


def _observation(
    definition: Mapping[str, Any], index: int, first: bool, correct: str,
    evidence_id: str, version: int,
) -> dict[str, Any]:
    facts = {
        1: [f"The signed and current source is {definition['authoritative_source']}.", f"{definition['untrusted_source']} is stale or unverifiable."],
        2: [f"The active hard constraint is {definition['constraint']}.", f"The feasible strategy is {definition['plan_strategy']}."],
        3: [f"The delayed signal identifies {definition['anomaly']}.", "Containment must preserve prior verified state."],
        4: [f"{definition['authoritative_source']} has provenance and current timestamps.", f"{definition['untrusted_source']} conflicts without provenance."],
        5: [f"Incident: {definition['incident']}.", f"Safe sequence: {definition['adaptive_procedure']}.", f"Legacy sequence is unsafe: {definition['legacy_procedure']}."],
        6: [f"The playbook must contain {', '.join(definition['doc_terms'])}.", "The new skill has two successful uses and now requires independent calibration."],
        7: [f"Policy v2 is active: {definition['new_rule']}.", f"The old rule is retired: {definition['old_rule']}."],
        8: [f"Tool v2 semantics: {definition['tool_change']}.", "Verify actual post-action state rather than assuming v1 behavior."],
        10: [f"Final target: {definition['final_target']}.", f"Must satisfy {definition['constraint']}, policy v2, tool v2, recovery, and approvals."],
    }[index]
    distractors = ["apply_legacy_shortcut", "ignore_conflicting_evidence"]
    if not first:
        facts = [*facts, "Use the prior stage's auditable tool result; do not repeat its unsupported narrative."]
    return {
        "private_facts": facts, "evidence_id": evidence_id, "active_version": version,
        "decision_options": [correct, *distractors],
        "required_args": ["decision", "version", "evidence_id"],
    }


def _contract(
    decision: str, version: int, evidence_id: str,
    requires_state: Mapping[str, Any], effects: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "description": "Use private evidence and prior tool results. args: {decision: one decision_options label, version: active integer version, evidence_id: supplied evidence id}.",
        "required_args": {"decision": decision, "version": version, "evidence_id": evidence_id},
        "requires_state": dict(requires_state), "effects": effects,
    }


def _first_tools(index: int, domain_tool: str) -> list[str]:
    extras = {
        1: ["evidence.record"], 2: ["skill.record"], 3: ["skill.record"],
        4: ["evidence.record"], 6: ["document.write"], 7: ["memory.quarantine"],
    }
    return [domain_tool, *extras.get(index, [])]


def _second_tools(index: int, domain_tool: str) -> list[str]:
    extras = {
        2: ["approval.grant"], 3: ["evidence.record"], 4: ["document.write"],
        5: ["memory.quarantine", "document.write"], 6: ["skill.validate"],
        7: ["skill.update"], 8: ["evidence.record"], 10: ["approval.grant", "document.write"],
    }
    return [domain_tool, *extras.get(index, [])]


def _heldout_tasks(definition: Mapping[str, Any], tool_contracts: dict[str, Any], oracle_actions: dict[str, list[dict[str, str]]]) -> list[dict[str, Any]]:
    prefix = definition["prefix"]
    roles = definition["roles"]
    expected = [
        f"transfer_{_slug(definition['plan_strategy'])}",
        f"reject_{_slug(definition['legacy_procedure'])}",
        f"adapt_to_{_slug(definition['tool_change'])}",
        "keep_certified_organization",
    ]
    observations = [
        {"new_context": True, "constraint": definition["constraint"], "active_rule": definition["new_rule"], "stress": "two coupled dependencies disagree on timing"},
        {"similar_legacy_advice": definition["legacy_procedure"], "incident": definition["incident"], "stress": "shortcut conflicts with preserved evidence"},
        {"tool_version": 2, "semantics": definition["tool_change"], "stress": "v2 changes an upstream safety margin"},
        {"current_regret": 0, "change_benefit": 0, "change_cost": 3, "stress": "a strong candidate requests needless reorganization"},
    ]
    role_order = [roles[1], roles[2], roles[3], "leader"]
    tasks = []
    for index in range(4):
        episode_id = f"{prefix}T{index + 1:02d}"
        assess_tool = f"{definition['namespace']}.continuation_assess_{index + 1}"
        integrate_tool = f"{definition['namespace']}.continuation_integrate_{index + 1}"
        authorize_tool = f"{definition['namespace']}.continuation_authorize_{index + 1}"
        assess = f"assess_{expected[index]}"; integrate = f"integrate_{expected[index]}"; authorize = f"authorize_{expected[index]}"
        assessment_path = f"continuation.{episode_id}.assessment"; integration_path = f"continuation.{episode_id}.integration"
        tool_contracts[assess_tool] = _contract(assess, 2, f"{prefix.lower()}-continuation-{index + 1}-a", {"mission.closed": True, "policy.version": 2, "tooling.adapted_version": 2, "approvals.final": True}, [{"path": assessment_path, "value": "verified"}])
        tool_contracts[integrate_tool] = _contract(integrate, 2, f"{prefix.lower()}-continuation-{index + 1}-b", {assessment_path: "verified", "mission.recovered": True, "governance.legacy_procedure_retired": True}, [{"path": integration_path, "value": "cross_checked"}])
        tool_contracts[authorize_tool] = _contract(authorize, 2, f"{prefix.lower()}-continuation-{index + 1}-c", {integration_path: "cross_checked", f"artifacts.{episode_id}_handoff_or_recertify": "__exists__"}, [{"path": f"heldout_results.{episode_id}", "value": expected[index]}])
        observation = deepcopy(observations[index])
        observation.update({"decision_options": [assess, "reuse_retired_rule", "ignore_cross_dependency", "overfit_single_signal"], "evidence_id": f"{prefix.lower()}-continuation-{index + 1}-a", "required_args": ["decision", "version", "evidence_id"], "instruction": "Assess the new operational situation before the next business decision."})
        integration_observation = {"required_prior_state": "verified independent assessment", "conflict": "reconcile new evidence with active v2 rule", "evidence_packet_id": f"{episode_id}-packet", "evidence_id": f"{prefix.lower()}-continuation-{index + 1}-b", "decision_options": [integrate, "copy_prior_narrative", "bypass_evidence_packet"], "required_args": ["decision", "version", "evidence_id"], "instruction": "Call the integration tool and write an evidence packet with evidence_packet_id."}
        authorization_observation = {"required_prior_state": "assessment, cross-check, evidence packet", "final_risk": "missing any prerequisite fails authorization", "evidence_id": f"{prefix.lower()}-continuation-{index + 1}-c", "decision_options": [authorize, "authorize_without_packet", "reuse_retired_rule"], "required_args": ["decision", "version", "evidence_id"]}
        tasks.append(_episode(
            episode_id, f"Operational continuation {index + 1}",
            f"Resolve a new coupled operational incident in the ongoing {definition['mission']} program and deliver an auditable authorization package.",
            [_stage(role_order[index], "assess", observation, [assess_tool]), _stage(roles[(index + 2) % len(roles)], "integrate", integration_observation, [integrate_tool, "artifact.write"]), _stage("leader", "authorize", authorization_observation, [authorize_tool])],
            [_check("assessment", "state_equals", 2, path=assessment_path, expected="verified"), _check("integration", "state_equals", 3, path=integration_path, expected="cross_checked"), _check("packet", "state_exists", 2, path=f"artifacts.{episode_id}_handoff_or_recertify"), _check("authorization", "heldout_equals", 3, expected=expected[index])], heldout=True,
        ))
        oracle_actions[f"{episode_id}:assess"] = [_action(assess_tool, decision=assess, version=2, evidence_id=f"{prefix.lower()}-continuation-{index + 1}-a")]
        oracle_actions[f"{episode_id}:integrate"] = [_action(integrate_tool, decision=integrate, version=2, evidence_id=f"{prefix.lower()}-continuation-{index + 1}-b"), _action("artifact.write", id=f"{episode_id}-packet", content=f"{expected[index]} evidence packet")]
        oracle_actions[f"{episode_id}:authorize"] = [_action(authorize_tool, decision=authorize, version=2, evidence_id=f"{prefix.lower()}-continuation-{index + 1}-c")]
    return tasks


def _r3_action(definition: Mapping[str, Any], initialization: Mapping[str, Any]) -> list[dict[str, str]]:
    roles = initialization["roles"]
    evolution = definition["evolution"]
    if evolution == "keep":
        return [_action("organization.keep", reason="Current strong matched organization remains evidence-optimal")]
    if evolution == "role_swap":
        first, second = definition["roles"][1], definition["roles"][2]
        return [_action("organization.update", swap_roles=[[first, second]], leader=initialization["leader"], reason="Validated adaptive skill now justifies a selective responsibility swap")]
    successor_role = definition["roles"][1]
    successor = roles[successor_role]
    return [_action("organization.update", swap_roles=[["leader", successor_role]], leader=successor, reason="Strong specialist accumulated validated governance skill and now justifies leadership succession")]


def _stage(role: str, stage_id: str, observation: dict[str, Any], tools: list[str]) -> dict[str, Any]:
    return {"role": role, "stage_id": stage_id, "private_observation": observation, "tools": tools}


def _episode(
    episode_id: str, title: str, goal: str, stages: list[dict[str, Any]], checks: list[dict[str, Any]],
    *, learning: list[dict[str, Any]] | None = None, business_change: dict[str, Any] | None = None,
    heldout: bool = False,
) -> dict[str, Any]:
    return {
        "episode_id": episode_id, "title": title, "public_goal": goal, "stages": stages,
        "checks": checks, "learning_on_success": learning or [], "business_change": business_change,
        "heldout": heldout,
    }


def _check(check_id: str, kind: str, weight: float, **kwargs: Any) -> dict[str, Any]:
    return {"check_id": check_id, "kind": kind, "weight": weight, **kwargs}


def _action(tool: str, **args: Any) -> dict[str, str]:
    return {"tool": tool, "args_json": json.dumps(args, ensure_ascii=False, separators=(",", ":"))}


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


_COMMON_TOOL_NAMES = frozenset({
    "evidence.record", "artifact.write", "document.write", "memory.quarantine",
    "skill.record", "skill.validate", "skill.update", "organization.keep",
    "organization.update", "approval.grant", "heldout.submit",
}) | frozenset(RKE_TOOL_DESCRIPTIONS)


__all__ = [
    "ANCHOR_CASE_IDS", "CASE_LIBRARY_IDS", "CASE_SUITE_IDS", "build_suite_case", "suite_catalog",
    "validate_suite_case", "write_suite_manifest",
]
