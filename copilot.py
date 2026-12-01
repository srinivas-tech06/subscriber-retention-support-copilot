"""Root entrypoint wrapper exposing the Retention Copilot (src/support/copilot.py)."""

from __future__ import annotations

from src.support.copilot import RetentionBrief, build_brief, run_retention_briefs


__all__ = ["RetentionBrief", "build_brief", "run_retention_briefs"]


if __name__ == "__main__":
    summary = run_retention_briefs()
    print("Retention briefs generated:")
    print("  valid_briefs_count:", summary["valid_briefs_count"])
    print("  risk_band_counts:", summary["risk_band_counts"])
    print("  recommended_action_counts:", summary["recommended_action_counts"])
