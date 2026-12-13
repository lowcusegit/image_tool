# image_tool/src/reports.py

"""Report generation for the image analysis tool (Feature 7.2)."""

from __future__ import annotations

import html as html_module
import json
from pathlib import Path
from typing import Any, Iterable


def format_text_report(
    groups: Iterable[Any] | None = None,
    results: Iterable[dict[str, Any]] | None = None,
) -> str:
    """Format duplicate groups and search results as human-readable text.

    Args:
        groups: Iterable of :class:`DuplicateGroup` objects.
        results: Iterable of search result dicts from :meth:`ImageFeatureDatabase.search_similarity`.

    Returns:
        A formatted text string.
    """
    lines: list[str] = []

    if groups:
        group_list = list(groups)
        if group_list:
            lines.append("=" * 60)
            lines.append("DUPLICATE GROUPS")
            lines.append("=" * 60)
            for idx, group in enumerate(group_list, start=1):
                lines.append(f"\nGroup {idx}")
                lines.append(f"  Minimum distance: {group.minimum_distance}")
                lines.append("  Images:")
                for img in group.images:
                    lines.append(f"    {img.path}")
            lines.append("")

    if results:
        result_list = list(results)
        if result_list:
            lines.append("=" * 60)
            lines.append("SIMILARITY SEARCH RESULTS")
            lines.append("=" * 60)
            for idx, result in enumerate(result_list, start=1):
                lines.append(f"\n{idx}. {Path(result['path']).name}")
                lines.append(f"   Path:      {result['path']}")
                lines.append(f"   Score:     {result['composite_score']:.4f}")
                lines.append(f"   Matches:   {result['good_matches_count']}  Ratio: {result['ratio']:.4f}")
                lines.append(f"   Avg Dist:  {result['distance_avg']:.2f}")
                if result.get('ransac_verified'):
                    lines.append(f"   RANSAC:    inliers={result['ransac_inliers']}  ratio={result['ransac_ratio']:.4f}")
                if result.get('semantic_score') is not None:
                    lines.append(f"   Semantic:  {result['semantic_score']:.4f}")
            lines.append("")

    if not lines:
        return "No results to report."

    return "\n".join(lines)


def format_json_report(
    groups: Iterable[Any] | None = None,
    results: Iterable[dict[str, Any]] | None = None,
    root_path: str | Path | None = None,
) -> str:
    """Format duplicate groups and search results as JSON.

    Args:
        groups: Iterable of :class:`DuplicateGroup` objects.
        results: Iterable of search result dicts.
        root_path: Optional root path for relative paths in group output.

    Returns:
        A JSON string.
    """
    report: dict[str, Any] = {}

    if groups:
        group_list = list(groups)
        if group_list:
            report["duplicate_groups"] = [
                group.to_dict(root_path) for group in group_list
            ]

    if results:
        result_list = list(results)
        if result_list:
            report["search_results"] = list(result_list)

    if not report:
        report["message"] = "No results to report."

    from cli import _json_default
    return json.dumps(report, indent=2, default=_json_default)


def generate_html_report(
    groups: Iterable[Any] | None = None,
    results: Iterable[dict[str, Any]] | None = None,
    output_path: str | Path | None = None,
) -> str:
    """Generate an HTML report with duplicate groups and search results.

    The HTML includes thumbnails (via relative paths) and side-by-side
    comparison tables. User-controlled paths and filenames are HTML-escaped.

    Args:
        groups: Iterable of :class:`DuplicateGroup` objects.
        results: Iterable of search result dicts.
        output_path: Path to write the HTML file. If ``None``, returns the
            HTML string without writing.

    Returns:
        The generated HTML string.
    """
    group_data: list[dict[str, Any]] = []
    if groups:
        for group in groups:
            gd = group.to_dict()
            gd["images"] = [
                {
                    "path": html_module.escape(str(img["path"])),
                    "filename": html_module.escape(img["filename"]),
                    **{k: v for k, v in img.items() if k not in ("path", "filename")},
                }
                for img in gd.get("images", [])
            ]
            gd["images_html"] = [
                {
                    "path": html_module.escape(str(img["path"])),
                    "filename": html_module.escape(img["filename"]),
                }
                for img in gd.get("images", [])
            ]
            group_data.append(gd)

    result_data: list[dict[str, Any]] = []
    if results:
        for result in results:
            rd = {
                "path": html_module.escape(str(result.get("path", ""))),
                "relative_path": html_module.escape(str(result.get("relative_path", ""))),
                "filename": html_module.escape(str(result.get("filename", ""))),
                "composite_score": result.get("composite_score"),
                "good_matches_count": result.get("good_matches_count", 0),
                "ratio": result.get("ratio", 0.0),
                "distance_avg": result.get("distance_avg", 0.0),
                "ransac_verified": result.get("ransac_verified", False),
                "ransac_inliers": result.get("ransac_inliers", 0),
                "ransac_ratio": result.get("ransac_ratio", 0.0),
                "semantic_score": result.get("semantic_score"),
            }
            result_data.append(rd)

    html_content = _render_html(group_data, result_data)

    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).write_text(html_content, encoding="utf-8")

    return html_content


def _json_default(obj: Any) -> Any:
    """Convert numpy types for JSON serialization in HTML reports."""
    import numpy as np
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _render_html(groups: list[dict[str, Any]], results: list[dict[str, Any]]) -> str:
    """Render the HTML template with the given data."""
    groups_json = json.dumps(groups, indent=2, default=_json_default)
    results_json = json.dumps(results, indent=2, default=_json_default)

    css = """\
<style>
  body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; margin: 2rem; background: #f5f5f5; }
  h1 { color: #333; }
  h2 { color: #555; border-bottom: 2px solid #ddd; padding-bottom: 0.5rem; margin-top: 2rem; }
  .group { background: #fff; border-radius: 8px; padding: 1rem; margin-bottom: 1rem; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }
  .group h3 { margin-top: 0; color: #333; }
  .group table { width: 100%; border-collapse: collapse; }
  .group td, .group th { padding: 0.5rem; text-align: left; border-bottom: 1px solid #eee; }
  .result { background: #fff; border-radius: 8px; padding: 1rem; margin-bottom: 0.5rem; box-shadow: 0 1px 3px rgba(0,0,0,0.1); display: flex; justify-content: space-between; align-items: center; }
  .result .path { font-family: monospace; font-size: 0.9rem; color: #333; }
  .result .score { font-weight: bold; color: #2196F3; }
  .empty { color: #888; font-style: italic; }
  code { background: #f0f0f0; padding: 0.2rem 0.4rem; border-radius: 4px; }
</style>"""

    js_groups = """\
function renderGroups(data) {
  var container = document.getElementById('groups');
  if (!data || data.length === 0) {
    container.innerHTML = '<p class="empty">No duplicate groups found.</p>';
    return;
  }
  var html = '';
  data.forEach(function(g, i) {
    html += '<div class="group">';
    html += '<h3>Group ' + (i + 1) + ' &mdash; Minimum distance: <code>' + g.minimum_distance + '</code></h3>';
    html += '<table><tr><th>#</th><th>Filename</th><th>Path</th></tr>';
    g.images_html.forEach(function(img, j) {
      html += '<tr><td>' + (j + 1) + '</td><td>' + img.filename + '</td><td><code>' + img.path + '</code></tr>';
    });
    html += '</table></div>';
  });
  container.innerHTML = html;
}"""

    js_results = """\
function renderResults(data) {
  var container = document.getElementById('results');
  if (!data || data.length === 0) {
    container.innerHTML = '<p class="empty">No similarity results found.</p>';
    return;
  }
  var html = '';
  data.forEach(function(r, i) {
    html += '<div class="result">';
    html += '<div><div class="path">' + (r.filename || r.path) + '</div>';
    html += '<div style="font-size:0.8rem;color:#888;">' + r.path + '</div></div>';
    html += '<div style="text-align:right;">';
    html += '<div class="score">Score: ' + (r.composite_score != null ? r.composite_score.toFixed(4) : 'N/A') + '</div>';
    html += '<div style="font-size:0.8rem;color:#666;">Matches: ' + r.good_matches_count + ' | Ratio: ' + (r.ratio != null ? r.ratio.toFixed(4) : 'N/A') + '</div>';
    if (r.ransac_verified) {
      html += '<div style="font-size:0.8rem;color:#4CAF50;">RANSAC: ' + r.ransac_inliers + ' inliers</div>';
    }
    if (r.semantic_score != null) {
      html += '<div style="font-size:0.8rem;color:#9C27B0;">Semantic: ' + r.semantic_score.toFixed(4) + '</div>';
    }
    html += '</div></div>';
  });
  container.innerHTML = html;
}"""

    return """\
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Image Comparison Report</title>
""" + css + """
</head>
<body>
<h1>Image Comparison Report</h1>

<h2>Duplicate Groups</h2>
<div id="groups"></div>

<h2>Similarity Search Results</h2>
<div id="results"></div>

<script>
var groupsData = """ + groups_json + """;
var resultsData = """ + results_json + """;

""" + js_groups + """

""" + js_results + """

renderGroups(groupsData);
renderResults(resultsData);
</script>
</body>
</html>"""


if __name__ == "__main__":
    import sys
    print("reports.py \u2014 use via cli.py commands with --json or --output flags.")
