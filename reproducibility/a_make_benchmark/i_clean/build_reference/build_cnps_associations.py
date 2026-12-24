"""Build a CSV of CNPS associations from every currently searchable alliance page.

One row per association, carrying its alliance's crosswalk labels and NVC
hierarchy. Alliances whose page lists no associations get one row with a blank
association so no alliance is dropped.

    uv run build_cnps_associations.py --output cnps_associations.csv
"""
import argparse
import csv
import html
import re
import ssl
import time
from datetime import date
from pathlib import Path
from urllib.request import Request, urlopen

BASE_URL = 'https://vegetation.cnps.org'
# Date-filtered search is the only query that lists every alliance; plain /search returns just the form.
INVENTORY_URL = BASE_URL + '/search?year_added=1900&page_size=1000'

# python.org macOS Python ships without CA certificates, so use certifi's bundle when installed.
try:
    import certifi
    SSL_CONTEXT = ssl.create_default_context(cafile=certifi.where())
except ImportError:
    SSL_CONTEXT = ssl.create_default_context()
# The CNPS server negotiates a 1024-bit Diffie-Hellman key, which OpenSSL's default security level 2 rejects (DH_KEY_TOO_SMALL). Level 1 accepts it; certificates are still verified.
SSL_CONTEXT.set_ciphers('DEFAULT:@SECLEVEL=1')

# Output column -> label in the first cell of a row in the alliance page's key/value tables.
PAGE_FIELDS = {
    'mcv_1995': 'MCV (1995)',
    'nvcs_2009': 'NVCS (2009)',
    'calveg': 'Calveg',
    'holland': 'Holland',
    'munz': 'Munz',
    'whr': 'WHR',
    'alliance_ca_code': 'CDFW CA Code',
    'formation_class': 'Formation Class',
    'formation_subclass': 'Formation Subclass',
    'formation': 'Formation',
    'division': 'Division',
    'macrogroup': 'Macro Group',
    'group': 'Group',
}
COLUMNS = list(PAGE_FIELDS) + ['alliance', 'association', 'cnps_alliance_id', 'cnps_alliance_url', 'date_referenced', 'common_name']


def clean(fragment):
    """Turn an HTML fragment into plain text.

    Removes tags (e.g. the <i> around species names), decodes entities like
    &amp;, and collapses runs of whitespace into single spaces.
    """
    return re.sub(r'\s+', ' ', html.unescape(re.sub(r'<[^>]+>', ' ', fragment))).strip()


def fetch(url, delay=0.25):
    """Download a page"""
    for attempt in range(3):
        try:
            with urlopen(Request(url, headers={'User-Agent': 'cnps-reference-builder'}), timeout=30, context=SSL_CONTEXT) as r:
                text = r.read().decode('utf-8', errors='replace')
            break
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
    time.sleep(delay)
    return text


def parse_alliance_page(text):
    """Extract one alliance's fields and its association names from page HTML.

    Returns (row, associations): row maps every PAGE_FIELDS column plus
    'alliance' to a string ('' when the page lacks that field), and
    associations is the de-duplicated list of association names in page order.
    """
    # Both the crosswalk table and the NVC hierarchy table use <td class="key">Label</td><td>Value</td> rows
    fields = {clean(k): clean(v) for k, v in re.findall(
        r'<td class="key">(.*?)</td>\s*<td>(.*?)</td>', text, flags=re.S)}
    row = {col: fields.get(label, '') for col, label in PAGE_FIELDS.items()}

    # The alliance scientific name is in the <title>: "CNPS Alliance: Abies amabilis".
    title = re.search(r'<title>\s*CNPS Alliance:(.*?)</title>', text, flags=re.S)
    row['alliance'] = clean(title.group(1)) if title else ''
    subtitle = re.search(r'<span class="subtitle">(.*?)</span>', text, flags=re.S)
    row['common_name'] = clean(subtitle.group(1)) if subtitle else ''

    # Associations are <li> items under the "Associations" header (possibly split into several sub-lists).
    block = re.search(r'<h4 class="header">Associations</h4>(.*?)</div>', text, flags=re.S)
    associations = []
    for item in re.findall(r'<li>(.*?)</li>', block.group(1) if block else '', flags=re.S):
        # Drop trailing citation markers such as "[1], [2], [9]".
        name = re.sub(r'(?:\s*,?\s*\[\d+\])+$', '', clean(item))
        if name and name not in associations:
            associations.append(name)
    return row, associations


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--delay-seconds', type=float, default=0.25)
    args = p.parse_args()
    today = date.today().isoformat()

    # 1. Get the list of searchable alliance page IDs from the search results.
    inventory = fetch(INVENTORY_URL, args.delay_seconds)
    reported = re.findall(r'\((\d+) results\)', inventory)
    ids = sorted(set(re.findall(r'href="/alliance/(\d+)"', inventory)), key=int)
    # Completeness check: the links found must match the result count CNPS reports.
    if len(reported) != 1 or len(ids) != int(reported[0]):
        raise SystemExit(f'Incomplete inventory: reported={reported}, links found={len(ids)}')

    # 2. Fetch and parse each alliance page, emitting one row per association.
    rows = []
    for n, page_id in enumerate(ids, 1):
        url = f'{BASE_URL}/alliance/{page_id}'
        alliance, associations = parse_alliance_page(
            fetch(url, args.delay_seconds))
        # Fail if the page layout changed
        if not alliance['alliance'] or not re.fullmatch(r'\d{2}\.\d{3}\.\d{2}', alliance['alliance_ca_code']):
            raise SystemExit(f'Could not parse alliance name/CA code from {url}')
        meta = dict(cnps_alliance_id=page_id, cnps_alliance_url=url, date_referenced=today)
        # `or ['']` keeps alliances with no listed associations as a single blank-association row.
        rows += [dict(alliance, association=a, **meta) for a in associations or ['']]
        if n % 25 == 0:
            print(f'{n}/{len(ids)} pages', flush=True)

    # 3. Write the CSV.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    print(f'Wrote {len(rows)} rows from {len(ids)} alliance pages to {args.output}')


if __name__ == '__main__':
    main()
