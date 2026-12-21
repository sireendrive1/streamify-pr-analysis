"""Unit tests for v1.4.0 Commit 2: context intelligence, static checks, and semantic sharding."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from analyzer.context import (
    build_pr_contract_header,
    cluster_coupled_files,
    hydrate_candidate_context,
)
from analyzer.fetcher import ChangedFile, parse_patch
from analyzer.packet import (
    STD_BUDGET_TOKENS,
    ZEN5_BUDGET_TOKENS,
    budget_for_tier,
    build_shard_plan,
    est_tokens,
    partition_files,
)
from analyzer.static_checks import check_expect_actual_parity, check_migration_stragglers


def _make_cf(path: str, patch: str, status: str = "modified") -> ChangedFile:
    cf = ChangedFile(path=path, status=status, additions=10, deletions=2, patch=patch)
    cf.lines = parse_patch(patch)
    return cf


class TestContextIntelligence(unittest.TestCase):
    def test_pr_contract_header_prioritizes_core_types_and_caps_tokens(self):
        coord = _make_cf(
            "core/ui/BackPriorityCoordinator.kt",
            "@@ -0,0 +1,6 @@\n"
            "+package core.ui\n"
            "+enum class BackLayer { SHEET, DIALOG, NAV }\n"
            "+class BackPriorityCoordinator {\n"
            "+    fun register(layer: BackLayer) {}\n"
            "+}\n"
            "+private fun internalHelper() {}\n",
        )
        many_helpers = [
            _make_cf(
                f"ui/Screen{i}.kt",
                f"@@ -0,0 +1,2 @@\n+fun helperScreen{i}(arg: String, other: Int) {{}}\n",
            )
            for i in range(40)
        ]
        header = build_pr_contract_header(
            "Deterministic Z-order back handling", [coord, *many_helpers], max_tokens=200
        )
        self.assertIn("PR: Deterministic Z-order back handling", header)
        self.assertIn("enum class BackLayer", header)
        self.assertIn("class BackPriorityCoordinator", header)
        self.assertNotIn("internalHelper", header)
        self.assertLessEqual(est_tokens(header), 220)

    def test_coupled_clustering_keeps_pr718_core_files_together_in_shard0(self):
        coord = _make_cf(
            "core/back/BackPriorityCoordinator.kt",
            "@@ -0,0 +1,4 @@\n+package core.back\n+class BackPriorityCoordinator {}\n+enum class BackLayer { NAV }\n",
        )
        android_bridge = _make_cf(
            "android/AndroidBackBridge.kt",
            "@@ -0,0 +1,4 @@\n+package android.back\n+import core.back.BackPriorityCoordinator\n+fun installAndroid(c: BackPriorityCoordinator) {}\n",
        )
        jvm_handler = _make_cf(
            "jvm/PlatformBackHandler.jvm.kt",
            "@@ -0,0 +1,4 @@\n+package jvm.back\n+import core.back.BackLayer\n+fun registerJvm(layer: BackLayer) {}\n",
        )
        unrelated1 = _make_cf("ui/HomeScreen.kt", "@@ -0,0 +1,12 @@\n" + "\n".join(f"+val h{i} = {i}" for i in range(12)))
        unrelated2 = _make_cf("ui/SettingsScreen.kt", "@@ -0,0 +1,12 @@\n" + "\n".join(f"+val s{i} = {i}" for i in range(12)))

        files = [unrelated1, android_bridge, unrelated2, coord, jvm_handler]
        comps = cluster_coupled_files(files)
        self.assertEqual(
            {cf.path for cf in comps[0]},
            {coord.path, android_bridge.path, jvm_handler.path},
        )
        bins = partition_files(files, 2)
        self.assertTrue(
            {coord.path, android_bridge.path, jvm_handler.path}.issubset(set(bins[0])),
            f"expected core cluster in Shard 0, got {bins}",
        )

    def test_hydrate_candidate_context_includes_window_and_referenced_def(self):
        host_lines = [f"val line{i} = {i}" for i in range(1, 61)]
        host_lines[29] = "DesktopBackHandlerRegistry.register(coordinator)"
        head_contents = {
            "jvm/PlatformBackHandler.jvm.kt": "\n".join(host_lines),
            "jvm/DesktopBackHandlerRegistry.kt": (
                "object DesktopBackHandlerRegistry {\n"
                "    private var current: Any? = null\n"
                "    fun register(c: Any) { current = c }\n"
                "    fun unregister(c: Any) { if (current === c) current = null }\n"
                "}\n"
            ),
        }
        packet = hydrate_candidate_context(
            "jvm/PlatformBackHandler.jvm.kt", 30, head_contents=head_contents, window=5
        )
        self.assertIn("L0025", packet)
        self.assertIn("L0030 DesktopBackHandlerRegistry.register(coordinator)", packet)
        self.assertIn("L0035", packet)
        self.assertIn("DEF jvm/DesktopBackHandlerRegistry.kt:1 (DesktopBackHandlerRegistry)", packet)
        self.assertIn("if (current === c) current = null", packet)

    def test_tier_budgets(self):
        self.assertEqual(budget_for_tier("zen5"), ZEN5_BUDGET_TOKENS)
        self.assertEqual(budget_for_tier("ZEN5"), ZEN5_BUDGET_TOKENS)
        self.assertEqual(budget_for_tier("std"), STD_BUDGET_TOKENS)
        self.assertEqual(budget_for_tier(""), STD_BUDGET_TOKENS)


class TestStaticChecks(unittest.TestCase):
    def test_expect_actual_parity_flags_missing_platform(self):
        common = _make_cf(
            "composeApp/src/commonMain/kotlin/PlatformBackHandler.kt",
            "@@ -0,0 +1,1 @@\n+expect fun PlatformBackHandler(enabled: Boolean)\n",
        )
        android = _make_cf(
            "composeApp/src/androidMain/kotlin/PlatformBackHandler.android.kt",
            "@@ -0,0 +1,1 @@\n+actual fun PlatformBackHandler(enabled: Boolean) {}\n",
        )
        jvm_other = _make_cf(
            "composeApp/src/jvmMain/kotlin/Other.jvm.kt",
            "@@ -0,0 +1,1 @@\n+fun somethingElse() {}\n",
        )
        findings = check_expect_actual_parity([common, android, jvm_other])
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0]["bug_class"], "contract_mismatch")
        self.assertIn("jvmMain", findings[0]["issue"])

        jvm_ok = _make_cf(
            "composeApp/src/jvmMain/kotlin/PlatformBackHandler.jvm.kt",
            "@@ -0,0 +1,1 @@\n+actual fun PlatformBackHandler(enabled: Boolean) {}\n",
        )
        self.assertEqual(check_expect_actual_parity([common, android, jvm_ok]), [])

    def test_migration_straggler_scanner_requires_min_files(self):
        migrated = [
            _make_cf(
                f"ui/Screen{i}.kt",
                "@@ -1,2 +1,2 @@\n-LegacyBackHandler(onBack)\n+CoordinatorBackBridge(onBack)\n",
            )
            for i in range(3)
        ]
        head_contents = {
            "ui/LegacyModal.kt": "fun Modal() {\n    LegacyBackHandler(close)\n}\n",
        }
        hits = check_migration_stragglers(migrated, head_contents=head_contents)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["path"], "ui/LegacyModal.kt")
        self.assertEqual(hits[0]["line"], 2)
        self.assertIn("LegacyBackHandler", hits[0]["issue"])

        # Only 2 files migrated -> stays silent
        self.assertEqual(check_migration_stragglers(migrated[:2], head_contents=head_contents), [])

    def test_build_shard_plan_includes_contract_header_and_tier_budgets(self):
        f1 = _make_cf(
            "core/BackCoordinator.kt",
            "@@ -0,0 +1,2 @@\n+class BackCoordinator {}\n",
        )
        plan = build_shard_plan([f1], title="Add BackCoordinator")
        self.assertIn("Add BackCoordinator", plan["pr_contract_header"])
        self.assertIn("class BackCoordinator", plan["pr_contract_header"])
        self.assertEqual(plan["tier_budgets"], {"zen5": 4500, "std": 3000})
        self.assertEqual(plan["static_findings"], [])


if __name__ == "__main__":
    unittest.main()
