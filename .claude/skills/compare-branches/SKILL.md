---
name: compare-branches
description: >
  Use this skill when the user asks what is different between two branches, what is waiting to
  be released, or for update notes to announce to clients. Triggers include: "compare develop
  and main", "difference between staging and main", "what's on develop that isn't live",
  "what's in the next release", "list the updates for the client", "release notes from
  staging". It always asks which two branches to compare first, fetches both fresh, and
  produces a short, client-friendly bullet summary grouped by feature, followed by a release
  status table and guidance for the founder. Do NOT use it for PR descriptions (use
  pr-description) or code review.
---

# Compare Branches

Turns the gap between two branches into an update list a founder can read in a minute and
send to clients almost as-is.

Branch flow in this repo: **`develop` → `staging` → `main`**. `main` is live, `staging` is
pre-release, and `develop` is where finished feature PRs land. Deploys run from `staging` and
`main`.

---

## Step 1 — Ask which branches to compare (always, before any command)

Never assume the pair, even if an earlier turn compared two branches. Ask with
`AskUserQuestion`:

- **Question:** "Which branches do you want to compare?"
- **Header:** `Branches`
- **Options** (newer branch first; the second one is the base):
  1. `develop vs main`: everything built but not live yet
  2. `staging vs main`: what the next release will ship
  3. `develop vs staging`: what hasn't reached staging yet
- "Other" is added automatically, so the user can type any pair, such as a feature branch.

The first name is the **head** (newer). The second is the **base** (older, usually live).
"Compare A with B" means *what A has that B doesn't*.

If the answer names a branch that doesn't exist on `origin`, run
`git ls-remote --heads origin` and ask again with the real names.

The default audience is a **client announcement**. If the user says the list is for the team,
keep the same structure but add PR numbers.

---

## Step 2 — Fetch fresh

Branches move between asks, so never reuse numbers from an earlier turn.

```bash
git fetch origin <head> <base>
git log --oneline -1 origin/<head>
git log --oneline -1 origin/<base>
```

---

## Step 3 — Measure the gap in both directions

```bash
git log --oneline origin/<base>..origin/<head> | wc -l      # head ahead of base
git log --oneline origin/<head>..origin/<base> | wc -l      # base ahead of head
git diff --shortstat origin/<base>...origin/<head>          # size of what head adds
```

If the base is also ahead, check whether that is **real code** or just merge commits:

```bash
git log --oneline --no-merges origin/<head>..origin/<base>
git diff --stat origin/<head>...origin/<base>               # empty = no code difference
```

Merge commits alone ("Merge branch 'staging'") mean the base carries nothing the head lacks.
Report this in one line. Only flag it when the content diff is non-empty, and say whether the
change affects behaviour or is only formatting.

Always use the **three-dot** form (`base...head`) for diffs. It compares against the merge
base, so it shows only what head adds.

---

## Step 4 — Gather what changed

```bash
# The work itself, with dates, merge commits left out
git log --format='%h %ad %s' --date=short --no-merges origin/<base>..origin/<head>

# Which PRs it came through
git log --oneline --merges origin/<base>..origin/<head>

# Where it landed
for d in apps/pos apps/admin apps/web apps/auth packages shared; do
  printf "%-12s " $d; git diff --shortstat origin/<base>...origin/<head> -- $d; echo
done

# Database migrations: always list these, since they are the riskiest part of a release
git diff --name-only origin/<base>...origin/<head> -- packages/db/prisma/migrations \
  | sed 's|packages/db/prisma/migrations/||' | cut -d/ -f1 | sort -u

# New screens and components
git diff --name-status origin/<base>...origin/<head> -- apps/pos/app apps/admin/app | grep '^A'

# The UI's own words for each feature: name features the way sellers will see them
git diff origin/<base>...origin/<head> -- apps/pos/i18n/locales/en.ts | grep '^+'
git diff origin/<base>...origin/<head> -- apps/admin/i18n/locales/en.ts | grep '^+'
```

If a commit message is unclear, read its diff (`git show --stat <sha>`, then the relevant
file) before describing it. Never describe a feature from its branch name alone.

When comparing against `main`, also check where the third branch stands, so the status table
is accurate:

```bash
git log --oneline --no-merges origin/staging..origin/develop | wc -l
```

---

## Step 5 — Write the answer

The reader is the founder. Keep it short, plain, and ready to forward.

### Rules

- **Group by feature, not by commit.** Twenty commits about tills become one "Open & close the
  till" section.
- **Write outcomes, not code.** Say "Reports load faster for shops with long sales history",
  not "aggregate reports in SQL".
- Start each section with an emoji heading, followed by 2–6 bullets. Bold the key phrase in
  each bullet.
- Put the biggest customer-facing feature first. Put small fixes and "Database" last.
- Add the issue or PR number to a section heading only when the commits carry one (`— #232`).
- Leave commit hashes, file paths and function names out of the client-facing sections.
- Bundle internal-only work (refactors, docs, dev tooling, CI) into a single "Behind the
  scenes" line, or drop it.
- Never claim anything the diff doesn't show.

### Template

```markdown
## <Head> vs <Base>

**<Head> is N feature commits ahead** (X files, ~Y lines). <One line on whether the
third branch has any of it yet.>

<If a previous batch has since gone live: "✅ <summary> is now live on <Base>.">

---

### <emoji> <Feature name> — #<issue>
- **<Key phrase>**: <what the seller or buyer can now do>
- …

### <emoji> <Next feature>
- …

### 🖥️ Admin console          (only if changed)
### 🧾 Small fixes
### 🗄️ Database
- **N new migrations:** <plain-words list>

---

### 📋 Release guidance

| Branch | Status |
|---|---|
| **main** (live) | … |
| **staging** | … |
| **develop** | … |

- ℹ️ <What the base has that the head lacks, or "nothing, merge commits only".>
- ⚠️ **My recommendation:** <one or two sentences, e.g. what to test before release>
- 📣 **Best headline for clients:** *"<one sentence>"*
```

### Risk flags for the recommendation

Point out to the founder when the gap touches any of these, and suggest a staging test:

- **Money:** checkout, till counts, payouts, booth costs, reports' figures, pricing
- **Auth:** sign-in, two-factor, sessions, `apps/auth`, `better-auth` version
- **Database migrations:** always count them; call out any that drop or rewrite data
- **Email:** anything in `packages/email` or `apps/pos/app/emails`
- **Deploy:** `.github/workflows/`, `docker-compose.yml`, `.env.example` changes, which may
  need new server env vars

---

## Pitfalls

- **Stale numbers.** Always re-fetch. Another release may have gone out since the last ask.
- **Two-dot vs three-dot.** `git log A..B` for commits, `git diff A...B` for content. A
  two-dot diff includes the base's own changes and makes the list look larger than it is.
- **Merge noise.** `main` often looks "ahead" only because of `Merge branch 'staging'`
  commits. Check the content diff before reporting it.
- **Binary files** (`Bin 0 -> N bytes`) are images such as screenshots and mascots. Mention
  them only as part of a visual refresh.
- **Local branch names.** A fresh clone may have no local `develop` or `staging`. Always use
  `origin/<name>`.
