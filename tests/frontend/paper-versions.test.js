const test = require('node:test');
const assert = require('node:assert/strict');

const versions = require('../../site/assets/js/paper-versions.js');

const preprint = { id: 'arxiv:2503.21761v2', source: 'arxiv', source_type: 'preprint',
  venue: 'arXiv', year: 2025, date: '2025-03-27', url: '' };
const cvpr = { id: 'cvf:x', source: 'cvf', source_type: 'conference',
  venue: 'CVPR', year: 2025, date: '', url: '' };

test('preprint and conference version give an arrow timeline', () => {
  assert.equal(versions.versionTimeline({ versions: [preprint, cvpr] }), 'arXiv Mar 2025 → CVPR 2025');
});

test('a month is shown only for a real date', () => {
  assert.equal(versions.versionLabel(cvpr), 'CVPR 2025');
  assert.equal(versions.versionLabel({ ...preprint, date: '' }), 'arXiv 2025');
  assert.equal(versions.versionLabel({ ...cvpr, venue: 'ACL 2024', year: 2024 }), 'ACL 2024');
});

test('repeated venues collapse and single versions show nothing', () => {
  const copy = { ...cvpr, id: 'openalex:W1', source: 'openalex' };
  assert.equal(versions.versionTimeline({ versions: [preprint, cvpr, copy] }), 'arXiv Mar 2025 → CVPR 2025');
  assert.equal(versions.versionTimeline({ versions: [cvpr, copy] }), '');
  assert.equal(versions.versionTimeline({ versions: [] }), '');
  assert.equal(versions.versionTimeline({}), '');
  assert.equal(versions.versionTimeline(null), '');
});
