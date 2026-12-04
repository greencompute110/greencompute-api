from __future__ import annotations

import logging
from datetime import UTC, datetime

from sqlalchemy import select

from greencompute_persistence import create_db_engine, create_session_factory, init_database, session_scope
from greencompute_persistence.db import needs_bootstrap
from greencompute_persistence.orm import (
    AuditReportORM,
    CatalogSubmissionORM,
    DeploymentORM,
    GreenEnergyApplicationORM,
    GreenEnergyAttachmentORM,
    LeaseAssignmentORM,
    ManagedWalletORM,
    ManagedWalletPayoutORM,
    MinerWhitelistORM,
    ModelCatalogORM,
    ProbeChallengeORM,
    ProbeResultORM,
    ScoreCardHistoryORM,
    ScoreCardORM,
    UserORM,
    ValidatorCapabilityORM,
    WeightSnapshotORM,
    WorkloadORM,
)
from greencompute_validator.domain.managed_wallet import (
    ManagedWallet,
    WalletState,
    can_transition,
)
from greencompute_protocol import (
    AuditReport,
    CatalogSubmission,
    GreenEnergyApplication,
    GreenEnergyAttachment,
    MinerWhitelistEntry,
    ModelCatalogEntry,
    MultiNodeConfig,
    NodeCapability,
    ProbeChallenge,
    ProbeResult,
    ScoreCard,
    WeightSnapshot,
)


logger = logging.getLogger(__name__)


class ValidatorRepository:
    def __init__(self, database_url: str | None = None, bootstrap: bool | None = None) -> None:
        self.engine = create_db_engine(database_url)
        self.session_factory = create_session_factory(self.engine)
        if needs_bootstrap(str(self.engine.url), bootstrap):
            init_database(self.engine)

    # ──────────────────────────────────────────────────────────────────
    # ValidatorCapabilityORM is keyed by `hotkey` (one row per miner) but
    # supports multi-node-per-hotkey by nesting nodes inside the payload
    # JSON: payload = {"nodes": {node_id: <NodeCapability dict>, ...}}.
    #
    # Why: GPU-infra subnets like Lium/Chutes operate one logical "miner"
    # (a single Bittensor hotkey identity) that controls many physical
    # boxes. Without this nesting, every box's heartbeat would silently
    # overwrite the others' entries since the row is keyed by hotkey.
    #
    # Back-compat: `get_capability(hotkey)` and `list_capabilities()` still
    # return one NodeCapability per hotkey (a representative node) so
    # existing callers don't break. New per-node methods are below.
    # ──────────────────────────────────────────────────────────────────

    @staticmethod
    def _payload_to_nodes(payload: dict | None) -> list[NodeCapability]:
        """Parse stored payload into the per-node NodeCapability list.
        Handles both new shape ({"nodes": {...}}) and legacy single-node."""
        if not payload:
            return []
        if "nodes" in payload and isinstance(payload["nodes"], dict):
            return [NodeCapability(**n) for n in payload["nodes"].values()]
        # Legacy: payload was a single NodeCapability dict
        try:
            return [NodeCapability(**payload)]
        except Exception:
            return []

    def upsert_capability(self, capability: NodeCapability) -> NodeCapability:
        with session_scope(self.session_factory) as session:
            row = session.get(ValidatorCapabilityORM, capability.hotkey) or ValidatorCapabilityORM(
                hotkey=capability.hotkey, payload={"nodes": {}}
            )
            payload = dict(row.payload or {})
            nodes = dict(payload.get("nodes") or {})
            # Migrate legacy single-payload rows to multi-node shape on first write
            if not nodes and payload and "node_id" in payload:
                try:
                    legacy = NodeCapability(**payload)
                    nodes[legacy.node_id] = legacy.model_dump(mode="json")
                except Exception:
                    pass
            nodes[capability.node_id] = capability.model_dump(mode="json")
            row.payload = {"nodes": nodes}
            session.add(row)
        return capability

    def get_capability(self, hotkey: str) -> NodeCapability | None:
        """Return one representative NodeCapability for this hotkey.

        Back-compat wrapper for callers that don't care about multi-node.
        For multi-node-aware code, use `get_node_capabilities` instead."""
        nodes = self.get_node_capabilities(hotkey)
        return nodes[0] if nodes else None

    def get_node_capabilities(self, hotkey: str) -> list[NodeCapability]:
        with session_scope(self.session_factory) as session:
            row = session.get(ValidatorCapabilityORM, hotkey)
            return self._payload_to_nodes(row.payload) if row else []

    def list_capabilities(self) -> dict[str, NodeCapability]:
        """Back-compat: hotkey → one representative NodeCapability."""
        with session_scope(self.session_factory) as session:
            rows = session.scalars(select(ValidatorCapabilityORM)).all()
            out: dict[str, NodeCapability] = {}
            for row in rows:
                nodes = self._payload_to_nodes(row.payload)
                if nodes:
                    out[row.hotkey] = nodes[0]
            return out

    def list_node_capabilities(self) -> dict[str, list[NodeCapability]]:
        """Multi-node view: hotkey → list of NodeCapability (one per node)."""
        with session_scope(self.session_factory) as session:
            rows = session.scalars(select(ValidatorCapabilityORM)).all()
            return {row.hotkey: self._payload_to_nodes(row.payload) for row in rows}

    def sync_from_control_plane(self) -> int:
        """Mirror miners from control-plane's node_inventory → validator_capabilities.
        Aggregates multiple rows-per-hotkey from node_inventory into a single
        row in validator_capabilities, with all that hotkey's nodes nested
        under payload["nodes"]. Returns count of node rows ingested."""
        from greencompute_persistence.orm import NodeInventoryORM

        updated = 0
        # Group node_inventory rows by hotkey first, then write one
        # consolidated row per hotkey.
        by_hotkey: dict[str, dict[str, dict]] = {}
        with session_scope(self.session_factory) as session:
            nodes = session.scalars(select(NodeInventoryORM)).all()
            for node in nodes:
                payload = dict(node.payload or {})
                node_id = payload.get("node_id") or node.node_id
                by_hotkey.setdefault(node.hotkey, {})[node_id] = payload
                updated += 1

            for hotkey, nodes_dict in by_hotkey.items():
                cap_row = session.get(ValidatorCapabilityORM, hotkey)
                if cap_row is None:
                    cap_row = ValidatorCapabilityORM(
                        hotkey=hotkey, payload={"nodes": nodes_dict}
                    )
                else:
                    cap_row.payload = {"nodes": nodes_dict}
                session.add(cap_row)
        return updated

    def save_challenge(self, challenge: ProbeChallenge) -> ProbeChallenge:
        with session_scope(self.session_factory) as session:
            row = ProbeChallengeORM(
                challenge_id=challenge.challenge_id,
                hotkey=challenge.hotkey,
                node_id=challenge.node_id,
                kind=challenge.kind,
                payload=challenge.payload,
                created_at=challenge.created_at,
            )
            session.add(row)
        return challenge

    def void_challenge(self, challenge_id: str, reason: str) -> None:
        """Mark a challenge void (`payload["void"]` = why): the validator
        could not put it to the miner, so it counts for nobody."""
        with session_scope(self.session_factory) as session:
            row = session.get(ProbeChallengeORM, challenge_id)
            if row is not None:
                row.payload = {**(row.payload or {}), "void": reason}

    def get_challenge(self, challenge_id: str) -> ProbeChallenge | None:
        with session_scope(self.session_factory) as session:
            row = session.get(ProbeChallengeORM, challenge_id)
            if row is None:
                return None
            return ProbeChallenge(
                challenge_id=row.challenge_id,
                hotkey=row.hotkey,
                node_id=row.node_id,
                kind=row.kind,
                payload=row.payload,
                created_at=row.created_at,
            )

    def get_result(self, challenge_id: str, hotkey: str) -> ProbeResult | None:
        with session_scope(self.session_factory) as session:
            row = session.scalar(
                select(ProbeResultORM).where(
                    ProbeResultORM.challenge_id == challenge_id,
                    ProbeResultORM.hotkey == hotkey,
                )
            )
            if row is None:
                return None
            return ProbeResult(
                challenge_id=row.challenge_id,
                hotkey=row.hotkey,
                node_id=row.node_id,
                latency_ms=row.latency_ms,
                throughput=row.throughput,
                success=row.success,
                benchmark_signature=row.benchmark_signature,
                proxy_suspected=row.proxy_suspected,
                readiness_failures=row.readiness_failures,
                prompt_sha256=row.prompt_sha256,
                response_sha256=row.response_sha256,
                observed_at=row.observed_at,
            )

    def add_result(self, result: ProbeResult) -> ProbeResult:
        with session_scope(self.session_factory) as session:
            row = ProbeResultORM(
                challenge_id=result.challenge_id,
                hotkey=result.hotkey,
                node_id=result.node_id,
                latency_ms=result.latency_ms,
                throughput=result.throughput,
                success=result.success,
                benchmark_signature=result.benchmark_signature,
                proxy_suspected=result.proxy_suspected,
                readiness_failures=result.readiness_failures,
                # A.5 anti-proxy audit trail — without these every stored
                # probe row carried null digests and auditors couldn't
                # verify the miner served the nonce-bearing prompt.
                prompt_sha256=result.prompt_sha256,
                response_sha256=result.response_sha256,
                observed_at=result.observed_at,
            )
            session.add(row)
        return result

    def list_results(
        self, hotkey: str | None = None, since: datetime | None = None
    ) -> list[ProbeResult]:
        """Probe results, optionally filtered to a hotkey and to those observed
        at/after `since` (the scoring window — see score_probe_lookback_days)."""
        with session_scope(self.session_factory) as session:
            stmt = select(ProbeResultORM)
            if hotkey is not None:
                stmt = stmt.where(ProbeResultORM.hotkey == hotkey)
            if since is not None:
                stmt = stmt.where(ProbeResultORM.observed_at >= since)
            rows = session.scalars(stmt).all()
            return [
                ProbeResult(
                    challenge_id=row.challenge_id,
                    hotkey=row.hotkey,
                    node_id=row.node_id,
                    latency_ms=row.latency_ms,
                    throughput=row.throughput,
                    success=row.success,
                    benchmark_signature=row.benchmark_signature,
                    proxy_suspected=row.proxy_suspected,
                    readiness_failures=row.readiness_failures,
                    prompt_sha256=row.prompt_sha256,
                    response_sha256=row.response_sha256,
                    observed_at=row.observed_at,
                )
                for row in rows
            ]

    def save_scorecard(self, scorecard: ScoreCard) -> ScoreCard:
        with session_scope(self.session_factory) as session:
            row = session.get(ScoreCardORM, scorecard.hotkey) or ScoreCardORM(hotkey=scorecard.hotkey)
            row.capacity_weight = scorecard.capacity_weight
            row.reliability_score = scorecard.reliability_score
            row.performance_score = scorecard.performance_score
            row.security_score = scorecard.security_score
            row.fraud_penalty = scorecard.fraud_penalty
            row.utilization_score = scorecard.utilization_score
            row.rental_revenue_bonus = scorecard.rental_revenue_bonus
            row.final_score = scorecard.final_score
            row.computed_at = scorecard.computed_at
            session.add(row)
        return scorecard

    def list_scorecards(self) -> dict[str, ScoreCard]:
        with session_scope(self.session_factory) as session:
            rows = session.scalars(select(ScoreCardORM)).all()
            return {
                row.hotkey: ScoreCard(
                    hotkey=row.hotkey,
                    capacity_weight=row.capacity_weight,
                    reliability_score=row.reliability_score,
                    performance_score=row.performance_score,
                    security_score=row.security_score,
                    fraud_penalty=row.fraud_penalty,
                    utilization_score=row.utilization_score,
                    rental_revenue_bonus=row.rental_revenue_bonus,
                    final_score=row.final_score,
                    computed_at=row.computed_at,
                )
                for row in rows
            }

    def save_snapshot(self, snapshot: WeightSnapshot) -> WeightSnapshot:
        with session_scope(self.session_factory) as session:
            row = WeightSnapshotORM(
                snapshot_id=snapshot.snapshot_id,
                netuid=snapshot.netuid,
                weights=snapshot.weights,
                created_at=snapshot.created_at,
            )
            session.add(row)
        return snapshot

    def list_snapshots(self, netuid: int | None = None) -> list[WeightSnapshot]:
        with session_scope(self.session_factory) as session:
            stmt = select(WeightSnapshotORM)
            if netuid is not None:
                stmt = stmt.where(WeightSnapshotORM.netuid == netuid)
            rows = session.scalars(stmt).all()
            return [
                WeightSnapshot(
                    snapshot_id=row.snapshot_id,
                    netuid=row.netuid,
                    weights=row.weights,
                    created_at=row.created_at,
                )
                for row in rows
            ]

    # --- Miner whitelist ---

    def add_whitelist_entry(self, entry: MinerWhitelistEntry) -> MinerWhitelistEntry:
        with session_scope(self.session_factory) as session:
            row = session.get(MinerWhitelistORM, entry.hotkey) or MinerWhitelistORM(hotkey=entry.hotkey)
            row.label = entry.label
            row.energy_source = entry.energy_source
            row.notes = entry.notes
            row.approved_at = entry.approved_at
            session.add(row)
        return entry

    def remove_whitelist_entry(self, hotkey: str) -> bool:
        with session_scope(self.session_factory) as session:
            row = session.get(MinerWhitelistORM, hotkey)
            if row is None:
                return False
            session.delete(row)
            return True

    def get_whitelist_entry(self, hotkey: str) -> MinerWhitelistEntry | None:
        with session_scope(self.session_factory) as session:
            row = session.get(MinerWhitelistORM, hotkey)
            if row is None:
                return None
            return MinerWhitelistEntry(
                hotkey=row.hotkey,
                label=row.label,
                energy_source=row.energy_source,
                notes=row.notes or "",
                approved_at=row.approved_at,
            )

    def list_whitelist(self) -> list[MinerWhitelistEntry]:
        with session_scope(self.session_factory) as session:
            rows = session.scalars(select(MinerWhitelistORM)).all()
            return [
                MinerWhitelistEntry(
                    hotkey=row.hotkey,
                    label=row.label,
                    energy_source=row.energy_source,
                    notes=row.notes or "",
                    approved_at=row.approved_at,
                )
                for row in rows
            ]

    def is_whitelisted(self, hotkey: str) -> bool:
        with session_scope(self.session_factory) as session:
            return session.get(MinerWhitelistORM, hotkey) is not None

    # --- Green-energy applications ---

    def _app_from_orm(self, row: GreenEnergyApplicationORM) -> GreenEnergyApplication:
        return GreenEnergyApplication(
            application_id=row.application_id,
            hotkey=row.hotkey,
            payout_address=row.payout_address,
            signature=row.signature,
            organization=row.organization,
            energy_source=row.energy_source,
            description=row.description or "",
            details=getattr(row, "details", None) or {},
            status=row.status,
            reviewer_notes=row.reviewer_notes or "",
            submitted_at=row.submitted_at,
            reviewed_at=row.reviewed_at,
        )

    def _attachment_from_orm(self, row: GreenEnergyAttachmentORM) -> GreenEnergyAttachment:
        return GreenEnergyAttachment(
            attachment_id=row.attachment_id,
            application_id=row.application_id,
            filename=row.filename,
            content_type=row.content_type,
            size_bytes=row.size_bytes,
            data_b64=row.data_b64,
            uploaded_at=row.uploaded_at,
        )

    def create_application(self, app: GreenEnergyApplication) -> GreenEnergyApplication:
        with session_scope(self.session_factory) as session:
            row = GreenEnergyApplicationORM(
                application_id=app.application_id,
                hotkey=app.hotkey,
                payout_address=app.payout_address,
                signature=app.signature,
                organization=app.organization,
                energy_source=app.energy_source,
                description=app.description,
                details=app.details or {},
                status=app.status,
                submitted_at=app.submitted_at,
            )
            session.add(row)
        return app

    def add_attachment(self, att: GreenEnergyAttachment) -> GreenEnergyAttachment:
        with session_scope(self.session_factory) as session:
            row = GreenEnergyAttachmentORM(
                attachment_id=att.attachment_id,
                application_id=att.application_id,
                filename=att.filename,
                content_type=att.content_type,
                size_bytes=att.size_bytes,
                data_b64=att.data_b64,
                uploaded_at=att.uploaded_at,
            )
            session.add(row)
        return att

    def list_applications(self, status: str | None = None) -> list[GreenEnergyApplication]:
        with session_scope(self.session_factory) as session:
            q = select(GreenEnergyApplicationORM).order_by(GreenEnergyApplicationORM.submitted_at.desc())
            if status:
                q = q.where(GreenEnergyApplicationORM.status == status)
            rows = session.scalars(q).all()
            return [self._app_from_orm(r) for r in rows]

    def get_application(self, application_id: str) -> GreenEnergyApplication | None:
        with session_scope(self.session_factory) as session:
            row = session.get(GreenEnergyApplicationORM, application_id)
            return self._app_from_orm(row) if row else None

    def list_applications_by_hotkey(self, hotkey: str) -> list[GreenEnergyApplication]:
        with session_scope(self.session_factory) as session:
            rows = session.scalars(
                select(GreenEnergyApplicationORM)
                .where(GreenEnergyApplicationORM.hotkey == hotkey)
                .order_by(GreenEnergyApplicationORM.submitted_at.desc())
            ).all()
            return [self._app_from_orm(r) for r in rows]

    def list_attachments(self, application_id: str) -> list[GreenEnergyAttachment]:
        with session_scope(self.session_factory) as session:
            rows = session.scalars(
                select(GreenEnergyAttachmentORM).where(
                    GreenEnergyAttachmentORM.application_id == application_id
                )
            ).all()
            return [self._attachment_from_orm(r) for r in rows]

    def get_attachment(self, attachment_id: str) -> GreenEnergyAttachment | None:
        with session_scope(self.session_factory) as session:
            row = session.get(GreenEnergyAttachmentORM, attachment_id)
            return self._attachment_from_orm(row) if row else None

    def update_application_status(
        self, application_id: str, status: str, reviewer_notes: str = ""
    ) -> GreenEnergyApplication | None:
        from datetime import UTC, datetime

        with session_scope(self.session_factory) as session:
            row = session.get(GreenEnergyApplicationORM, application_id)
            if row is None:
                return None
            row.status = status
            row.reviewer_notes = reviewer_notes
            row.reviewed_at = datetime.now(UTC)
            session.add(row)
            return self._app_from_orm(row)

    # ------------------------------------------------------------------
    # Model catalog + submissions — Chutes-style shared inference pool
    # ------------------------------------------------------------------

    @staticmethod
    def _catalog_from_orm(row: ModelCatalogORM) -> ModelCatalogEntry:
        return ModelCatalogEntry(
            model_id=row.model_id,
            display_name=row.display_name or "",
            hf_repo=row.hf_repo or "",
            template=row.template or "vllm",
            min_vram_gb_per_gpu=row.min_vram_gb_per_gpu or 24,
            gpu_count=row.gpu_count or 1,
            max_model_len=row.max_model_len,
            visibility=row.visibility or "public",
            min_replicas=row.min_replicas if row.min_replicas is not None else 1,
            max_replicas=row.max_replicas,
            admin_notes=row.admin_notes or "",
            created_by_hotkey=row.created_by_hotkey,
            multi_node=(
                MultiNodeConfig.model_validate(row.multi_node)
                if isinstance(row.multi_node, dict) and row.multi_node
                else None
            ),
            image_override=row.image_override,
            extra_engine_args=list(row.extra_engine_args or []),
            extra_env=dict(row.extra_env or {}),
            created_at=row.created_at,
        )

    @staticmethod
    def _submission_from_orm(row: CatalogSubmissionORM) -> CatalogSubmission:
        return CatalogSubmission(
            submission_id=row.submission_id,
            model_id=row.model_id,
            hotkey=row.hotkey or "",
            signature=row.signature or "",
            display_name=row.display_name or "",
            hf_repo=row.hf_repo or "",
            template=row.template or "vllm",
            min_vram_gb_per_gpu=row.min_vram_gb_per_gpu or 24,
            gpu_count=row.gpu_count or 1,
            max_model_len=row.max_model_len,
            rationale=row.rationale or "",
            status=row.status or "pending",
            reviewer_notes=row.reviewer_notes or "",
            submitted_at=row.submitted_at,
            reviewed_at=row.reviewed_at,
        )

    def upsert_catalog_entry(self, entry: ModelCatalogEntry) -> ModelCatalogEntry:
        with session_scope(self.session_factory) as session:
            row = session.get(ModelCatalogORM, entry.model_id)
            if row is None:
                row = ModelCatalogORM(model_id=entry.model_id)
            row.display_name = entry.display_name
            row.hf_repo = entry.hf_repo
            row.template = entry.template
            row.min_vram_gb_per_gpu = entry.min_vram_gb_per_gpu
            row.gpu_count = entry.gpu_count
            row.max_model_len = entry.max_model_len
            row.visibility = entry.visibility
            row.min_replicas = entry.min_replicas
            row.max_replicas = entry.max_replicas
            row.admin_notes = entry.admin_notes
            row.created_by_hotkey = entry.created_by_hotkey
            # Persist the distributed topology, or clear it when an entry is
            # updated back to single-node.
            row.multi_node = (
                entry.multi_node.model_dump(mode="json")
                if entry.multi_node is not None
                else None
            )
            row.image_override = entry.image_override
            # Empty means "no tuning" — store NULL rather than [] / {} so the
            # column reads the same for a fresh row and a cleared one.
            row.extra_engine_args = list(entry.extra_engine_args) or None
            row.extra_env = dict(entry.extra_env) or None
            session.add(row)
        return entry

    def get_catalog_entry(self, model_id: str) -> ModelCatalogEntry | None:
        with session_scope(self.session_factory) as session:
            row = session.get(ModelCatalogORM, model_id)
            return self._catalog_from_orm(row) if row else None

    def list_catalog_entries(self, visibility: str | None = None) -> list[ModelCatalogEntry]:
        with session_scope(self.session_factory) as session:
            q = select(ModelCatalogORM).order_by(ModelCatalogORM.created_at.desc())
            if visibility:
                q = q.where(ModelCatalogORM.visibility == visibility)
            rows = session.scalars(q).all()
            return [self._catalog_from_orm(r) for r in rows]

    def delete_catalog_entry(self, model_id: str) -> bool:
        with session_scope(self.session_factory) as session:
            row = session.get(ModelCatalogORM, model_id)
            if row is None:
                return False
            session.delete(row)
            return True

    def create_catalog_submission(self, sub: CatalogSubmission, submitted_by_user_id: str | None = None) -> CatalogSubmission:
        with session_scope(self.session_factory) as session:
            row = CatalogSubmissionORM(
                submission_id=sub.submission_id,
                model_id=sub.model_id,
                hotkey=sub.hotkey,
                signature=sub.signature,
                submitted_by_user_id=submitted_by_user_id,
                display_name=sub.display_name,
                hf_repo=sub.hf_repo,
                template=sub.template,
                min_vram_gb_per_gpu=sub.min_vram_gb_per_gpu,
                gpu_count=sub.gpu_count,
                max_model_len=sub.max_model_len,
                rationale=sub.rationale,
                status=sub.status,
                submitted_at=sub.submitted_at,
            )
            session.add(row)
        return sub

    def get_catalog_submission(self, submission_id: str) -> CatalogSubmission | None:
        with session_scope(self.session_factory) as session:
            row = session.get(CatalogSubmissionORM, submission_id)
            return self._submission_from_orm(row) if row else None

    def list_catalog_submissions_by_hotkey(self, hotkey: str) -> list[CatalogSubmission]:
        with session_scope(self.session_factory) as session:
            rows = session.scalars(
                select(CatalogSubmissionORM)
                .where(CatalogSubmissionORM.hotkey == hotkey)
                .order_by(CatalogSubmissionORM.submitted_at.desc())
            ).all()
            return [self._submission_from_orm(r) for r in rows]

    def catalog_submitters(self, submission_ids: list[str]) -> dict[str, dict]:
        """submission_id -> {user_id, username, email} of the account that
        proposed it, for submissions made while signed in."""
        if not submission_ids:
            return {}
        with session_scope(self.session_factory) as session:
            rows = session.execute(
                select(CatalogSubmissionORM.submission_id, UserORM.user_id, UserORM.username, UserORM.email)
                .join(UserORM, UserORM.user_id == CatalogSubmissionORM.submitted_by_user_id)
                .where(CatalogSubmissionORM.submission_id.in_(submission_ids))
            ).all()
            return {sid: {"user_id": uid, "username": name, "email": email} for sid, uid, name, email in rows}

    def list_catalog_submissions(self, status: str | None = None) -> list[CatalogSubmission]:
        with session_scope(self.session_factory) as session:
            q = select(CatalogSubmissionORM).order_by(CatalogSubmissionORM.submitted_at.desc())
            if status:
                q = q.where(CatalogSubmissionORM.status == status)
            rows = session.scalars(q).all()
            return [self._submission_from_orm(r) for r in rows]

    def update_catalog_submission_status(
        self, submission_id: str, status: str, reviewer_notes: str = ""
    ) -> CatalogSubmission | None:
        from datetime import UTC, datetime

        with session_scope(self.session_factory) as session:
            row = session.get(CatalogSubmissionORM, submission_id)
            if row is None:
                return None
            row.status = status
            row.reviewer_notes = reviewer_notes
            row.reviewed_at = datetime.now(UTC)
            session.add(row)
            return self._submission_from_orm(row)

    # --- Flux-managed catalog deployments (Phase 2D) --------------------
    # Validator reconciles DeploymentORM rows directly so miners pick up
    # catalog replicas through their existing sync_leases poll. No new
    # HTTP path between miner and validator is needed.

    def get_catalog_workload_id(self, model_id: str) -> str | None:
        with session_scope(self.session_factory) as session:
            row = session.scalar(
                select(WorkloadORM).where(WorkloadORM.name == model_id)
            )
            return row.workload_id if row else None

    def list_flux_deployments(self, hotkey: str, node_id: str | None = None) -> list[dict]:
        """Return [(deployment_id, workload_id, model_id, state)] for live
        Flux-managed deployments on this miner. Excludes terminated (the
        reconciler treats terminated as 'no current replica').

        When node_id is given, the result is scoped to that node so a per-node
        reconcile only sees ITS OWN replicas — without this the reconciler
        terminated other nodes' healthy replicas (cross-node termination) and
        under-provisioned because a model already running on a sibling node was
        treated as 'existing' for the node being reconciled."""
        return self._list_flux_deployments(hotkey, node_id=node_id, include_terminated=False)

    def list_flux_deployments_incl_terminated(self, hotkey: str, node_id: str | None = None) -> list[dict]:
        """Same as list_flux_deployments but includes recently terminated
        rows. Used to populate failure cooldown — a recently-terminated
        (miner, model) pair blocks re-scheduling for a cooldown window."""
        return self._list_flux_deployments(hotkey, node_id=node_id, include_terminated=True)

    def _list_flux_deployments(
        self, hotkey: str, *, node_id: str | None = None, include_terminated: bool
    ) -> list[dict]:
        with session_scope(self.session_factory) as session:
            stmt = (
                select(
                    DeploymentORM.deployment_id,
                    DeploymentORM.workload_id,
                    DeploymentORM.state,
                    DeploymentORM.updated_at,
                    WorkloadORM.metadata_json,
                    DeploymentORM.node_id,
                    DeploymentORM.multi_node,
                )
                .join(WorkloadORM, WorkloadORM.workload_id == DeploymentORM.workload_id)
                .where(DeploymentORM.hotkey == hotkey)
            )
            if node_id is not None:
                stmt = stmt.where(DeploymentORM.node_id == node_id)
            if not include_terminated:
                stmt = stmt.where(DeploymentORM.state != "terminated")
            rows = session.execute(stmt).all()
            out: list[dict] = []
            for dep_id, wl_id, state, updated_at, meta, node_id, multi_node in rows:
                meta = meta or {}
                if meta.get("managed_by") != "flux":
                    continue
                out.append({
                    "deployment_id": dep_id,
                    "workload_id": wl_id,
                    "model_id": meta.get("catalog_model_id"),
                    "state": state,
                    "updated_at": updated_at,
                    "node_id": node_id,
                    # Set only for one rank of a distributed replica; the
                    # per-node reconciler skips these (they're owned by the
                    # fleet-level distributed reconciler).
                    "multi_node": multi_node,
                })
            return out

    def list_distributed_replica_rows(self, model_id: str | None = None) -> list[dict]:
        """Every live rank row of every distributed replica, across all nodes and
        operators. Pass `model_id` to scope to one model; omit for the fleet-wide
        view the admin dashboard uses."""
        with session_scope(self.session_factory) as session:
            stmt = (
                select(
                    DeploymentORM.deployment_id,
                    DeploymentORM.hotkey,
                    DeploymentORM.node_id,
                    DeploymentORM.state,
                    DeploymentORM.multi_node,
                )
                .where(DeploymentORM.state != "terminated")
                .where(DeploymentORM.multi_node.is_not(None))
            )
            out: list[dict] = []
            for dep_id, hotkey, node_id, state, multi_node in session.execute(stmt).all():
                if model_id is not None and (multi_node or {}).get("model_id") != model_id:
                    continue
                out.append({
                    "deployment_id": dep_id,
                    "hotkey": hotkey,
                    "node_id": node_id,
                    "state": state,
                    "multi_node": multi_node,
                })
            return out

    def create_flux_deployment(
        self,
        *,
        hotkey: str,
        node_id: str,
        workload_id: str,
        multi_node: dict | None = None,
    ) -> str:
        """Insert a DeploymentORM + LeaseAssignmentORM pinned to this miner.
        The miner picks it up on its next list_leases poll. No owner_user_id
        because catalog replicas are fleet-owned, not user-owned.

        `multi_node` is set only for one rank of a distributed replica (a model
        served across several nodes); NULL for ordinary single-node catalog
        replicas."""
        from datetime import UTC, datetime
        from uuid import uuid4

        deployment_id = str(uuid4())
        assignment_id = str(uuid4())
        now = datetime.now(UTC)
        with session_scope(self.session_factory) as session:
            session.add(DeploymentORM(
                deployment_id=deployment_id,
                workload_id=workload_id,
                owner_user_id=None,
                hotkey=hotkey,
                node_id=node_id,
                state="scheduled",
                requested_instances=1,
                ready_instances=0,
                hourly_rate_cents=0,
                metering_remainder_mcents=0,
                deployment_fee_usd=0.0,
                fee_acknowledged=True,
                warmup_state="pending",
                multi_node=multi_node,
                created_at=now,
                updated_at=now,
            ))
            session.add(LeaseAssignmentORM(
                assignment_id=assignment_id,
                deployment_id=deployment_id,
                workload_id=workload_id,
                hotkey=hotkey,
                node_id=node_id,
                assigned_at=now,
                expires_at=None,
                status="assigned",
            ))
        return deployment_id

    def read_demand_windows(self, model_id: str, now: "datetime | None" = None) -> dict:
        """Return rpm_10m / rpm_1h for one model, read off the per-minute
        stats table. Missing rows are treated as zero."""
        from datetime import UTC, datetime as _dt, timedelta

        from sqlalchemy import func

        from greencompute_persistence.orm import InferenceDemandStatsORM

        now = now or _dt.now(UTC)
        cutoff_10 = now - timedelta(minutes=10)
        cutoff_60 = now - timedelta(minutes=60)
        with session_scope(self.session_factory) as session:
            total_10 = session.scalar(
                select(func.coalesce(func.sum(InferenceDemandStatsORM.invocations), 0))
                .where(InferenceDemandStatsORM.model_id == model_id)
                .where(InferenceDemandStatsORM.window_start >= cutoff_10)
            ) or 0
            earliest_10 = session.scalar(
                select(func.min(InferenceDemandStatsORM.window_start))
                .where(InferenceDemandStatsORM.model_id == model_id)
                .where(InferenceDemandStatsORM.window_start >= cutoff_10)
            )
            total_60 = session.scalar(
                select(func.coalesce(func.sum(InferenceDemandStatsORM.invocations), 0))
                .where(InferenceDemandStatsORM.model_id == model_id)
                .where(InferenceDemandStatsORM.window_start >= cutoff_60)
            ) or 0
            earliest_60 = session.scalar(
                select(func.min(InferenceDemandStatsORM.window_start))
                .where(InferenceDemandStatsORM.model_id == model_id)
                .where(InferenceDemandStatsORM.window_start >= cutoff_60)
            )
        # Divide by the ACTUAL observed span (clamped to >=1 min, capped at the
        # nominal window) rather than the fixed 10/60, so a fresh deploy / sparse
        # data window reports the true requests-per-minute instead of dividing a
        # few minutes of traffic by the full window. At steady state span ==
        # 10/60 → identical to the previous behavior. No rows (earliest is None)
        # → nominal denominator → 0/10 == 0, preserving the zero contract.
        return {
            "rpm_10m": float(total_10) / self._span_minutes(now, earliest_10, 10.0),
            "rpm_1h": float(total_60) / self._span_minutes(now, earliest_60, 60.0),
        }

    @staticmethod
    def _span_minutes(now: "datetime", earliest: "datetime | None", nominal: float) -> float:
        """Observed minute-span for the demand window, clamped to [1, nominal]."""
        if earliest is None:
            return nominal
        if earliest.tzinfo is None:
            from datetime import UTC as _UTC
            earliest = earliest.replace(tzinfo=_UTC)
        span = (now - earliest).total_seconds() / 60.0
        return max(1.0, min(nominal, span))

    def count_pending_rentals(self, hotkey: str) -> int:
        """Count owner-bound (non-flux) rental deployments pinned to this
        hotkey that are still awaiting placement (not yet ready/terminal).
        Feeds the Flux rental demand signal so the idle flex pool tilts toward
        rentals when real rental demand is queued. Read-only."""
        from sqlalchemy import func

        pending_states = ("pending", "scheduled", "pulling", "starting")
        with session_scope(self.session_factory) as session:
            total = session.scalar(
                select(func.count())
                .select_from(DeploymentORM)
                .where(DeploymentORM.hotkey == hotkey)
                .where(DeploymentORM.owner_user_id.is_not(None))
                .where(DeploymentORM.state.in_(pending_states))
            )
            return int(total or 0)

    def prune_demand_stats(self, retention_hours: int = 48) -> int:
        """Drop demand rows older than `retention_hours`. Returns row count."""
        from datetime import UTC, datetime as _dt, timedelta

        from greencompute_persistence.orm import InferenceDemandStatsORM

        cutoff = _dt.now(UTC) - timedelta(hours=retention_hours)
        with session_scope(self.session_factory) as session:
            result = session.execute(
                InferenceDemandStatsORM.__table__.delete().where(
                    InferenceDemandStatsORM.window_start < cutoff
                )
            )
            return result.rowcount or 0

    def terminate_flux_deployment(self, deployment_id: str, *, force: bool = False) -> bool:
        """Terminate a Flux-managed deployment.

        By default a row already in `failed` is left alone, so the single-node
        reconciler keeps it as a historical record. `force=True` retires it
        anyway — required for distributed replicas: a replica is one logical
        unit, so when we decide to rebuild it, EVERY rank row must actually
        leave the active set. Otherwise the dead ranks keep their nodes marked
        busy, placement can never find free hardware, and the replica is
        deadlocked in a permanent rebuild loop (observed on the fleet
        2026-07-30). The row still persists as `terminated`, so history is kept.
        """
        from datetime import UTC, datetime

        with session_scope(self.session_factory) as session:
            dep = session.get(DeploymentORM, deployment_id)
            if dep is None or dep.state == "terminated":
                return False
            if dep.state == "failed" and not force:
                return False
            previous_state = dep.state
            dep.state = "terminated"
            dep.updated_at = datetime.now(UTC)
            session.add(dep)
            from greencompute_persistence.account_events import add_event, deployment_event

            add_event(session, deployment_event(dep, previous_state))
            lease = session.scalar(
                select(LeaseAssignmentORM).where(
                    LeaseAssignmentORM.deployment_id == deployment_id
                )
            )
            if lease is not None:
                lease.status = "terminated"
                session.add(lease)
            return True

    # --- Audit persistence (chutes-style per-epoch reports) -------------

    def save_scorecard_history(
        self,
        *,
        epoch_id: str,
        snapshot_id: str | None,
        scorecards: dict[str, ScoreCard],
    ) -> int:
        """Append one row per (hotkey, epoch) to scorecard_history. Called
        at epoch boundary alongside weight publishing. Returns row count."""
        from datetime import UTC, datetime

        rows = 0
        with session_scope(self.session_factory) as session:
            for hotkey, sc in scorecards.items():
                session.add(ScoreCardHistoryORM(
                    epoch_id=epoch_id,
                    snapshot_id=snapshot_id,
                    hotkey=hotkey,
                    capacity_weight=sc.capacity_weight,
                    reliability_score=sc.reliability_score,
                    performance_score=sc.performance_score,
                    security_score=sc.security_score,
                    fraud_penalty=sc.fraud_penalty,
                    utilization_score=sc.utilization_score,
                    rental_revenue_bonus=sc.rental_revenue_bonus,
                    final_score=sc.final_score,
                    computed_at=datetime.now(UTC),
                ))
                rows += 1
        return rows

    def save_audit_report(self, report: AuditReport) -> AuditReport:
        """Upsert an AuditReportORM row by epoch_id."""
        with session_scope(self.session_factory) as session:
            row = session.get(AuditReportORM, report.epoch_id) or AuditReportORM(
                epoch_id=report.epoch_id
            )
            row.netuid = report.netuid
            row.epoch_start_block = report.epoch_start_block
            row.epoch_end_block = report.epoch_end_block
            row.report_json = report.report_json
            row.report_sha256 = report.report_sha256
            row.signature = report.signature
            row.signer_hotkey = report.signer_hotkey
            row.chain_commitment_tx = report.chain_commitment_tx
            row.created_at = report.created_at
            session.add(row)
        return report

    @staticmethod
    def _audit_report_from_orm(row: AuditReportORM) -> AuditReport:
        return AuditReport(
            epoch_id=row.epoch_id,
            netuid=row.netuid,
            epoch_start_block=row.epoch_start_block,
            epoch_end_block=row.epoch_end_block,
            report_json=row.report_json,
            report_sha256=row.report_sha256,
            signature=row.signature,
            signer_hotkey=row.signer_hotkey,
            chain_commitment_tx=row.chain_commitment_tx,
            created_at=row.created_at,
        )

    def get_audit_report(self, epoch_id: str) -> AuditReport | None:
        with session_scope(self.session_factory) as session:
            row = session.get(AuditReportORM, epoch_id)
            return self._audit_report_from_orm(row) if row else None

    def latest_capacity_audit(self, netuid: int | None = None, scan: int = 5) -> AuditReport | None:
        """The newest audit report that holds a capacity audit. Only the
        last few are looked at: an epoch whose audit couldn't be made has
        none, and the one before it still stands."""
        with session_scope(self.session_factory) as session:
            stmt = select(AuditReportORM).order_by(AuditReportORM.epoch_end_block.desc()).limit(scan)
            if netuid is not None:
                stmt = stmt.where(AuditReportORM.netuid == netuid)
            for row in session.scalars(stmt).all():
                if isinstance(row.report_json, dict) and row.report_json.get("capacity_audit"):
                    return self._audit_report_from_orm(row)
        return None

    def list_audit_reports(self, limit: int = 100, offset: int = 0) -> list[AuditReport]:
        with session_scope(self.session_factory) as session:
            rows = session.scalars(
                select(AuditReportORM)
                .order_by(AuditReportORM.epoch_end_block.desc())
                .limit(limit)
                .offset(offset)
            ).all()
            return [self._audit_report_from_orm(r) for r in rows]

    def list_probe_challenges_in_block_range(
        self, start_block: int, end_block: int
    ) -> list[ProbeChallenge]:
        """Not actually filtered by block since we don't persist block number
        per probe — we filter by timestamp range estimated from block times.
        Caller passes already-resolved timestamps via `list_probe_challenges_since`."""
        raise NotImplementedError("use list_probe_challenges_since instead")

    def list_probe_challenges_since(self, since, until):
        with session_scope(self.session_factory) as session:
            rows = session.scalars(
                select(ProbeChallengeORM)
                .where(ProbeChallengeORM.created_at >= since)
                .where(ProbeChallengeORM.created_at < until)
                .order_by(ProbeChallengeORM.created_at.asc())
            ).all()
            return [
                ProbeChallenge(
                    challenge_id=r.challenge_id,
                    hotkey=r.hotkey,
                    node_id=r.node_id,
                    kind=r.kind,
                    payload=r.payload or {},
                    created_at=r.created_at,
                )
                for r in rows
            ]

    def list_probe_results_since(self, since, until):
        with session_scope(self.session_factory) as session:
            rows = session.scalars(
                select(ProbeResultORM)
                .where(ProbeResultORM.observed_at >= since)
                .where(ProbeResultORM.observed_at < until)
                .order_by(ProbeResultORM.observed_at.asc())
            ).all()
            return [
                ProbeResult(
                    challenge_id=r.challenge_id,
                    hotkey=r.hotkey,
                    node_id=r.node_id,
                    latency_ms=r.latency_ms,
                    throughput=r.throughput,
                    success=r.success,
                    benchmark_signature=r.benchmark_signature,
                    proxy_suspected=r.proxy_suspected,
                    readiness_failures=r.readiness_failures,
                    prompt_sha256=r.prompt_sha256,
                    response_sha256=r.response_sha256,
                    observed_at=r.observed_at,
                )
                for r in rows
            ]

    def list_weight_snapshots_in_block_range(
        self, netuid: int, start, end
    ) -> list[WeightSnapshot]:
        with session_scope(self.session_factory) as session:
            rows = session.scalars(
                select(WeightSnapshotORM)
                .where(WeightSnapshotORM.netuid == netuid)
                .where(WeightSnapshotORM.created_at >= start)
                .where(WeightSnapshotORM.created_at < end)
                .order_by(WeightSnapshotORM.created_at.asc())
            ).all()
            return [
                WeightSnapshot(
                    snapshot_id=r.snapshot_id,
                    netuid=r.netuid,
                    weights=r.weights,
                    created_at=r.created_at,
                )
                for r in rows
            ]

    # --- Platform-managed provider wallets -------------------------------
    #
    # Rows here hold custodied coldkey/hotkey mnemonics as ciphertext. Two rules
    # apply to everything below:
    #   * Never widen a return type to include the *_mnemonic_enc columns unless
    #     the caller is about to sign an extrinsic. `list_wallets_in_state` is
    #     deliberately the summary view because it feeds routes and logs.
    #   * State changes go through `advance_wallet_state`, which enforces the
    #     domain's transition table inside the transaction. A worker that writes
    #     `state` directly can strand a funded wallet or re-pay a provider.

    def _wallet_from_row(self, row: ManagedWalletORM) -> ManagedWallet:
        return ManagedWallet(
            wallet_id=row.wallet_id,
            application_id=row.application_id,
            coldkey_ss58=row.coldkey_ss58,
            hotkey_ss58=row.hotkey_ss58,
            coldkey_mnemonic_enc=row.coldkey_mnemonic_enc,
            hotkey_mnemonic_enc=row.hotkey_mnemonic_enc,
            payout_address=row.payout_address,
            state=WalletState(row.state),
            netuid=row.netuid,
            required_funding_tao=row.required_funding_tao,
            funded_tao=row.funded_tao,
            uid=row.uid,
            total_paid_alpha=row.total_paid_alpha,
            created_at=row.created_at,
            funded_at=row.funded_at,
            registered_at=row.registered_at,
            last_payout_at=row.last_payout_at,
            failure_reason=row.failure_reason,
        )

    def create_managed_wallet(self, wallet: ManagedWallet) -> ManagedWallet:
        with session_scope(self.session_factory) as session:
            session.add(ManagedWalletORM(
                wallet_id=wallet.wallet_id,
                application_id=wallet.application_id,
                coldkey_ss58=wallet.coldkey_ss58,
                hotkey_ss58=wallet.hotkey_ss58,
                coldkey_mnemonic_enc=wallet.coldkey_mnemonic_enc,
                hotkey_mnemonic_enc=wallet.hotkey_mnemonic_enc,
                payout_address=wallet.payout_address,
                state=str(wallet.state),
                netuid=wallet.netuid,
                required_funding_tao=wallet.required_funding_tao,
                funded_tao=wallet.funded_tao,
                uid=wallet.uid,
                total_paid_alpha=wallet.total_paid_alpha,
                created_at=wallet.created_at,
            ))
        return wallet

    def get_managed_wallet(self, wallet_id: str) -> ManagedWallet | None:
        with session_scope(self.session_factory) as session:
            row = session.get(ManagedWalletORM, wallet_id)
            return self._wallet_from_row(row) if row else None

    def get_managed_wallet_by_application(self, application_id: str) -> ManagedWallet | None:
        with session_scope(self.session_factory) as session:
            row = session.scalars(
                select(ManagedWalletORM)
                .where(ManagedWalletORM.application_id == application_id)
                .order_by(ManagedWalletORM.created_at.desc())
            ).first()
            return self._wallet_from_row(row) if row else None

    def list_managed_wallets_in_state(self, state: str) -> list[ManagedWallet]:
        """Wallets a worker should act on this tick."""
        with session_scope(self.session_factory) as session:
            rows = session.scalars(
                select(ManagedWalletORM)
                .where(ManagedWalletORM.state == str(state))
                .order_by(ManagedWalletORM.created_at.asc())
            ).all()
            return [self._wallet_from_row(r) for r in rows]

    def advance_managed_wallet(
        self,
        wallet_id: str,
        target: WalletState,
        *,
        funded_tao: float | None = None,
        uid: int | None = None,
        failure_reason: str | None = None,
        required_funding_tao: float | None = None,
        now: datetime | None = None,
    ) -> ManagedWallet | None:
        """Move a wallet to ``target``, refusing illegal transitions.

        The guard lives inside the transaction rather than in the worker so two
        workers racing on the same row cannot both act — the loser reads the
        already-advanced state and its transition is rejected. Returns None if
        the wallet is gone or the edge is illegal; callers must treat None as
        "someone else handled it", not as an error.
        """
        stamp = now or datetime.now(UTC)
        with session_scope(self.session_factory) as session:
            row = session.get(ManagedWalletORM, wallet_id)
            if row is None:
                return None
            current = WalletState(row.state)
            if not can_transition(current, target):
                logger.warning(
                    "refusing illegal managed-wallet transition %s -> %s for %s",
                    current, target, wallet_id,
                )
                return None
            row.state = str(target)
            if funded_tao is not None:
                row.funded_tao = funded_tao
            if required_funding_tao is not None:
                row.required_funding_tao = required_funding_tao
            if uid is not None:
                row.uid = uid
            # Clear a stale reason on any successful forward move, so an
            # operator reading the row isn't misled by a resolved failure.
            row.failure_reason = failure_reason
            if target is WalletState.FUNDED and row.funded_at is None:
                row.funded_at = stamp
            if target is WalletState.REGISTERED and row.registered_at is None:
                row.registered_at = stamp
            session.add(row)
            return self._wallet_from_row(row)

    def record_managed_payout(
        self,
        *,
        payout_id: str,
        wallet_id: str,
        destination: str,
        alpha_amount: float,
        netuid: int,
        status: str,
        extrinsic_hash: str | None = None,
        failure_reason: str | None = None,
        now: datetime | None = None,
    ) -> None:
        """Append a payout attempt to the ledger.

        Written BEFORE the extrinsic is submitted (status="submitting") and
        updated after, so a crash mid-flight leaves evidence that something was
        in flight rather than silence.
        """
        stamp = now or datetime.now(UTC)
        with session_scope(self.session_factory) as session:
            row = session.get(ManagedWalletPayoutORM, payout_id)
            if row is None:
                row = ManagedWalletPayoutORM(
                    payout_id=payout_id,
                    wallet_id=wallet_id,
                    destination=destination,
                    alpha_amount=alpha_amount,
                    netuid=netuid,
                    created_at=stamp,
                )
            row.status = status
            row.extrinsic_hash = extrinsic_hash
            row.failure_reason = failure_reason
            if status == "confirmed" and row.confirmed_at is None:
                row.confirmed_at = stamp
            session.add(row)

    def credit_managed_payout(
        self, wallet_id: str, alpha_amount: float, *, now: datetime | None = None
    ) -> None:
        """Add a CONFIRMED payout to the wallet's running total."""
        stamp = now or datetime.now(UTC)
        with session_scope(self.session_factory) as session:
            row = session.get(ManagedWalletORM, wallet_id)
            if row is None:
                return
            row.total_paid_alpha = (row.total_paid_alpha or 0.0) + alpha_amount
            row.last_payout_at = stamp
            session.add(row)

    def has_inflight_payout(self, wallet_id: str) -> bool:
        """Whether a payout for this wallet was submitted but never resolved.

        The payout worker refuses to start a second transfer while one is
        unresolved. Without this, a worker restart between submit and confirm
        would read the same accrued alpha and pay it out twice — the on-chain
        `extrinsic_hash` unique index catches an identical resubmission, but two
        *distinct* extrinsics for the same accrual would both succeed.
        """
        with session_scope(self.session_factory) as session:
            return session.scalars(
                select(ManagedWalletPayoutORM)
                .where(ManagedWalletPayoutORM.wallet_id == wallet_id)
                .where(ManagedWalletPayoutORM.status == "submitting")
            ).first() is not None

    def list_managed_payouts(self, wallet_id: str) -> list[dict]:
        with session_scope(self.session_factory) as session:
            rows = session.scalars(
                select(ManagedWalletPayoutORM)
                .where(ManagedWalletPayoutORM.wallet_id == wallet_id)
                .order_by(ManagedWalletPayoutORM.created_at.desc())
            ).all()
            return [
                {
                    "payout_id": r.payout_id,
                    "destination": r.destination,
                    "alpha_amount": r.alpha_amount,
                    "status": r.status,
                    "extrinsic_hash": r.extrinsic_hash,
                    "failure_reason": r.failure_reason,
                    "created_at": r.created_at,
                    "confirmed_at": r.confirmed_at,
                }
                for r in rows
            ]
