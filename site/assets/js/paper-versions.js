// Version timeline for a paper, e.g. "arXiv Mar 2025 → CVPR 2025".
// Reads the `versions` list written by the pipeline's dedup stage (issue #71).
// Each entry has venue, source, source_type, year and date ("YYYY-MM-DD" or "").
(function (root, factory) {
  if (typeof module === 'object' && module.exports) {
    module.exports = factory();
    return;
  }
  root.ResearchScopeVersions = factory();
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                  'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];

  function versionLabel(v) {
    if (!v) return '';
    const isArxiv = v.source === 'arxiv' || String(v.venue || '').toLowerCase() === 'arxiv';
    const venue = isArxiv ? 'arXiv' : String(v.venue || v.source || '').trim();
    if (!venue) return '';
    const m = /^(\d{4})-(\d{2})-\d{2}$/.exec(v.date || '');
    // A month is shown only when the source gave a real date.
    const when = m ? `${MONTHS[+m[2] - 1]} ${m[1]}` : (v.year ? String(v.year) : '');
    if (!when || venue.endsWith(when) || (!m && venue.endsWith(String(v.year)))) return venue;
    return `${venue} ${when}`;
  }

  // Labels in the stored order, with repeats (two copies of one venue) collapsed.
  function versionLabels(paper) {
    const out = [];
    for (const v of (paper && Array.isArray(paper.versions) ? paper.versions : [])) {
      const label = versionLabel(v);
      if (label && out[out.length - 1] !== label) out.push(label);
    }
    return out;
  }

  // "" unless the paper has at least two distinct versions.
  function versionTimeline(paper) {
    const labels = versionLabels(paper);
    return labels.length >= 2 ? labels.join(' → ') : '';
  }

  return { versionLabel, versionLabels, versionTimeline };
});
