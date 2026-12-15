"""Download every submission of a Kaggle competition (all pages, with private scores once revealed).

usage: python subs.py <competition-slug> [--out subs.csv]

The CLI `kaggle competitions submissions` shows only one page (max 200) and its page_number argument is
ignored; the API's next_page_token is the only way to get them all. Prints a short summary.
"""
import argparse, csv
from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.competitions.types.competition_api_service import ApiListSubmissionsRequest


def fetch(comp):
    api = KaggleApi(); api.authenticate()
    rows, tok = [], ''
    with api.build_kaggle_client() as k:
        while True:
            rq = ApiListSubmissionsRequest()
            rq.competition_name, rq.page_size, rq.page_token = comp, 200, tok
            resp = k.competitions.competition_api_client.list_submissions(rq)
            for s in resp.submissions:
                rows.append(dict(ref=s.ref, date_utc=s.date.strftime('%Y-%m-%d %H:%M'),
                                 description=(s.description or '').replace('\n', ' '),
                                 status=str(s.status).split('.')[-1],
                                 public=s.public_score or '', private=s.private_score or ''))
            tok = resp.next_page_token
            if not tok:
                break
    return sorted(rows, key=lambda r: r['date_utc'])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('comp'); ap.add_argument('--out', default='subs.csv')
    a = ap.parse_args()
    R = fetch(a.comp)
    with open(a.out, 'w', newline='', encoding='utf8') as f:
        w = csv.DictWriter(f, fieldnames=list(R[0])); w.writeheader(); w.writerows(R)
    done = [r for r in R if r['public']]
    today = R[-1]['date_utc'][:10] if R else ''
    print(f'{len(R)} submissions -> {a.out}; scored {len(done)}; on {today} UTC: '
          f"{sum(r['date_utc'].startswith(today) for r in R)}")
    if done:
        b = max(done, key=lambda r: float(r['public']))
        print('best public', b['public'], 'private', b['private'] or '?', '|', b['description'][:80])
        if any(r['private'] for r in done):
            p = max((r for r in done if r['private']), key=lambda r: float(r['private']))
            print('best private', p['private'], 'public', p['public'], '|', p['description'][:80])
