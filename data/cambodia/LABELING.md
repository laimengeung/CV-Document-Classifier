# Labeling the Cambodian photo set

These photos are our real-world test set. A label mistake here changes the headline result, so please follow
these rules exactly.

## Where things go

- **Photos go in `data/cambodia/images/`.** Any of `.jpg .jpeg .png .webp`. Do not rename them after labeling.
- **iPhone users: no HEIC.** iPhones save `.HEIC` by default, which our code cannot open. Either set
  *Settings → Camera → Formats → Most Compatible* before taking the photos, or export them as JPG.
- **Labels go in `data/cambodia/labels.csv`.** Start from `labels_template.csv`. Excel or Google Sheets is fine:
  save or download as **CSV (UTF-8)** (in Excel: *Save As → CSV UTF-8 (Comma delimited)*, not plain "CSV").
  One row per photo. Empty rows are ignored.
- **Blur personal data before you add a photo:** names, phone numbers, account numbers, addresses, signatures,
  ID numbers and QR codes. The photos will appear in the report and the demo.

## The appearance rule

**Label by what the document looks like, not by the word printed on it.**

- A **receipt** is a narrow slip (thermal or small paper) handed over at payment, without billing addresses, even
  if it says "Invoice".
- An **invoice** is a full A4/A5 page with seller and buyer details and an itemised table, even if it says
  "Receipt".
- Write the printed word in `printed_title`. That is how we study "form vs title" later.
- If you honestly cannot decide, pick the closer label and set `ambiguous` to `yes`. Do not force it.

## Columns

| Column | Allowed values | Notes |
|---|---|---|
| `filename` | the exact file name in `images/` | Case matters: `IMG_1.JPG` is not `IMG_1.jpg`. |
| `label` | `invoice`, `receipt`, `utility_bill`, `bank_statement`, `quote`, `credit_note`, `delivery_note`, `certificate`, `other` | **Always fill `label`.** Use `other` for documents outside the 8 types. |
| `subtype` | `electricity`, `water`, or empty | **`subtype` only for utility bills.** Leave it empty for every other label. |
| `source` | free text, e.g. `EDC`, `ABA Bank`, `Lucky Hardware` | Who issued the document. Use the same spelling every time. |
| `printed_title` | free text, e.g. `invoice`, `receipt`, `tax invoice`, `both`, `none` | The title printed on the page, in English or Khmer. `both` if it shows two (e.g. "Invoice / Receipt"), `none` if there is none. The analysis maps it to a type by keywords ("Tax Invoice" → invoice, "វិក្កយបត្រ" → invoice), so copy the title as printed. |
| `ambiguous` | `yes` / `no` (or empty = no) | `yes` if the appearance does not clearly match one label. |
| `notes` | free text (Khmer is fine) | Anything useful. |

Capitals and extra spaces do not matter (`Utility Bill ` becomes `utility_bill`); spelling does. When notebook
04 loads the file it checks every row and lists any problems, including photos with no row and rows with no
photo.
