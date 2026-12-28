"""Export portfolio JSON data into clean Markdown documents for RAG ingestion.

Usage:
    uv run python scripts/sync_portfolio.py \
        --portfolio-dir /Users/user/matan2288-AI-Developer-portfolio-2026-main
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_PORTFOLIO_DIR = ROOT_DIR.parent / "matan2288-AI-Developer-portfolio-2026-main"
DEFAULT_OUTPUT_DIR = ROOT_DIR / "documents"


def render_profile(portfolio: dict) -> str:
    stats_lines = "\n".join(
        f"- **{item.get('label', '')}:** {item.get('value', '')}"
        for item in portfolio.get("stats", [])
    )
    availability = portfolio.get(
        "aboutBio2",
        "Tel Aviv, Israel · Available for hybrid or remote roles.",
    )
    availability = portfolio.get(
        "aboutBio2",
        "Tel Aviv, Israel · Available for hybrid or remote roles.",
    )
    return (
        f"""# Matan Elmaliach — Profile & Overview

- **Full Name:** Matan Elmaliach
- **Headline:** {portfolio.get("title", "AI-Driven Software Developer")}
- **Location:** {portfolio.get("location", "Tel Aviv, Israel")}
- **Availability:** {availability}
- **Contact Email:** {portfolio.get("contactEmail", "matan2288@gmail.com")}
- **LinkedIn:** {portfolio.get("linkedInUrl", "https://www.linkedin.com/in/matan-elmaliach/")}
- **Blog:** {portfolio.get("blogUrl", "https://devblog.app/")}

## Summary
{portfolio.get("heroBio", "")}

## {portfolio.get("aboutTitle", "About Matan")}
{portfolio.get("aboutBio1", "")}

## Key Highlights
{stats_lines}
""".strip()
        + "\n"
    )


def render_experience(experiences: list[dict]) -> str:
    sections = ["# Work Experience — Matan Elmaliach (Amdocs)\n"]
    for exp in experiences:
        latest_tag = " (Current Role)" if exp.get("isLatest") else ""
        bullets = "\n".join(f"- {bullet}" for bullet in exp.get("bullets", []))
        skills = ", ".join(exp.get("skills", []))
        sections.append(
            f"""## {exp.get("role", "")} — {exp.get("company", "")}{latest_tag}
- **Employer / Program:** Amdocs (Client: {exp.get("company", "")})
- **Period:** {exp.get("period", "")}
- **Location:** {exp.get("location", "")}
- **Core Skills & Technologies:** {skills}

### Key Achievements & Responsibilities
{bullets}
"""
        )
    return "\n".join(sections).strip() + "\n"


def render_skills(skills: list[dict]) -> str:
    sections = ["# Technical Skills & Stack — Matan Elmaliach\n"]
    for category in skills:
        items = ", ".join(category.get("items", []))
        sections.append(f"## {category.get('title', '')}\n{items}\n")
    return "\n".join(sections).strip() + "\n"


def render_certifications(certifications: list[dict]) -> str:
    sections = ["# Certifications & Education — Matan Elmaliach\n"]
    for cert in certifications:
        skills = ", ".join(cert.get("skills", []))
        sections.append(
            f"""## {cert.get("title", "")}
- **Issuer:** {cert.get("issuer", "")}
- **Category:** {cert.get("category", "")}
- **Topic:** {cert.get("topic", "")}
- **Credential ID:** {cert.get("credentialId", "")}
- **Verification URL:** {cert.get("verificationUrl", "")}
- **Skills Covered:** {skills}

{cert.get("description", "")}
"""
        )
    return "\n".join(sections).strip() + "\n"


def render_recommendations(
    site_recs: list[dict],
    linkedin_raw: dict | None,
) -> str:
    extra_by_id: dict[str, dict] = {}
    if linkedin_raw:
        items = linkedin_raw.get("data", {}).get("items", [])
        for item in items:
            rec = item.get("recommender", {})
            pub_id = rec.get("public_identifier")
            if pub_id:
                extra_by_id[f"rec-{pub_id}"] = {
                    "date": item.get("date", ""),
                    "relationship": item.get("type", ""),
                    "headline": rec.get("description", ""),
                }

    sections = ["# Colleague & Manager Recommendations (LinkedIn) — Matan Elmaliach\n"]
    for rec in site_recs:
        extra = extra_by_id.get(rec.get("id", ""), {})
        relationship = extra.get("relationship", "")
        date = extra.get("date", "")
        meta_lines = [
            f"- **Role:** {rec.get('role', '')} at {rec.get('company', '')}",
        ]
        if relationship:
            meta_lines.append(f"- **Relationship:** {relationship}")
        if date:
            meta_lines.append(f"- **Date:** {date}")
        if rec.get("linkedInUrl"):
            meta_lines.append(f"- **LinkedIn:** {rec['linkedInUrl']}")
        meta_block = "\n".join(meta_lines)
        sections.append(
            f"""## Recommendation from {rec.get("author", "")}
{meta_block}

> {rec.get("quote", "").replace(chr(10), chr(10) + "> ")}
"""
        )
    return "\n".join(sections).strip() + "\n"


def sync_portfolio(portfolio_dir: Path, output_dir: Path) -> list[Path]:
    site_content_path = portfolio_dir / "content" / "siteContent.json"
    if not site_content_path.exists():
        raise FileNotFoundError(f"Could not find {site_content_path}")

    site_content = json.loads(site_content_path.read_text(encoding="utf-8"))
    linkedin_path = portfolio_dir / "linkedin_recommendations.json"
    linkedin_raw = (
        json.loads(linkedin_path.read_text(encoding="utf-8")) if linkedin_path.exists() else None
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    files_to_write = {
        "profile.md": render_profile(site_content.get("portfolio", {})),
        "experience.md": render_experience(site_content.get("experiences", [])),
        "skills.md": render_skills(site_content.get("skills", [])),
        "certifications.md": render_certifications(site_content.get("certifications", [])),
        "recommendations.md": render_recommendations(
            site_content.get("recommendations", []),
            linkedin_raw,
        ),
    }

    written: list[Path] = []
    for filename, content in files_to_write.items():
        target = output_dir / filename
        target.write_text(content, encoding="utf-8")
        written.append(target)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync portfolio JSON into Markdown RAG docs.")
    parser.add_argument(
        "--portfolio-dir",
        type=Path,
        default=DEFAULT_PORTFOLIO_DIR,
        help="Path to the portfolio repository",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Destination folder for generated Markdown documents",
    )
    args = parser.parse_args()
    written = sync_portfolio(args.portfolio_dir, args.output_dir)
    for path in written:
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
