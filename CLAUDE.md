# BanglaMemo

## Project

BanglaMemo started as a digital image processing project: a small Bangla/English receipt OCR dataset (`Dataset_PaddleOCR/`, `Labeled_CSV/`, `merged_labels.csv`) plus the scripts that prepare, augment, validate and merge it. See `README.md` and `Project_Report.md`.

The goal now is to build an end-to-end SaaS expense tracker on top of it:

- **Receipt capture**: users photograph receipts, from handwritten Bangla receipts at roadside shops to printed English supermarket receipts, and the app turns them into expenses.
- **Voice entry** (planned): users say what they spent in Bangla, English or a mix, and the app creates the transactions.
- **Ask about expenses** (planned): users ask an AI assistant questions about their spending.

The aim is to build it properly: a roadmap, architecture and system design, and engineering best practices throughout.

## Agent skills

### Issue tracker

Issues and specs live in GitHub Issues for `SaminYeaserKhan/BanglaMemo`. See `docs/agents/issue-tracker.md`.

### Triage labels

Default vocabulary: `needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: `GLOSSARY.md` + `docs/adr/` at the repo root. See `docs/agents/domain.md`.

## Working agreement

The owner is learning end-to-end development and has not hand-coded much; about 10 hours a week go into this project.

- Work in small tickets, test-first (`/tdd`).
- Every pull request explains, in plain language, what changed and why; the owner reviews each one before it merges.
- When a new concept comes up (APIs, migrations, authentication, ...), offer a short `/teach` session before relying on it.
- Leave small, well-scoped pieces for the owner to write by hand, with hints.
