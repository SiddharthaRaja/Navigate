# The exam: 4,498 real Hyderabad listings (25 Dec 2026)

Everything needed to check or repeat the numbers on the site.

| File | What it holds |
|---|---|
| `test_addresses.csv` | 5,796 addresses with the pin they are scored against. `split`: `real_lesser_known` (2,999) and `real_random` (1,499) are the headline set; `old_real` (299) comes from the older test; `relation` (999) is mostly generated text about landmarks |
| `answers.csv` | the point given by Navigate, its 8 Dec version, and four baselines with no language model |
| `google_distances.csv` | how far Google's answer was from the pin, in metres (empty = no answer). Google's points are not stored |
| `confidence.csv` | Navigate's own estimate of being within 500 m |
| `score.py` | `python benchmark/score.py` prints every table, with 95% ranges |
| `google_run.py` | repeats the Google run with your own key (5,796 billable requests) |

## Google settings

Geocoding API, 25 Dec 2026, 14:15 UTC. Raw address text with control characters removed, first result, `region=in`, `components=country:IN`, `bounds=17.25,78.25|17.6,78.7`. All 5,796 addresses were answered. Google's results were not used to train, tune or choose anything.

## Read this before quoting it

- It is one city and one kind of address: public business listings, not addresses typed by customers.
- Navigate's search holds about 32,000 other listings from the same public source (Overture). Google had no such help. So: "in the same range as Google on this test", not "better than Google".
- Google is clearly better within 100 m.
- Listing pins are noisy. Two listings of the same detailed address are within 500 m of each other only about 61% of the time.
- The `relation` rows are mostly text from Navigate's own generator, so they say nothing useful about Google.
- The final model was fixed before this test was scored. The four search-only and pincode baselines were scored afterwards, for comparison only; nothing was chosen from them.

Listings: Overture Maps Foundation. Map data © OpenStreetMap contributors, ODbL.
