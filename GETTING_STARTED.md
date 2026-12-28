# Getting started with SynthLayer (no coding needed)

## What it does, in three sentences
SynthLayer lets you ask an AI questions about your business data **without giving the AI your data**. It builds a realistic
fake copy of your data on your own computer; the AI only ever sees the column names, value ranges and 5 fake sample rows; the
answer is then calculated on your real data, on your computer. It also tells you how closely the fake data matches the real data.

## 1. Install (Mac)
1. Unzip the folder you were given.
2. **Double-click `SynthLayer.command`.** The first time, macOS will refuse because the file comes from the internet:
   right-click it, choose **Open**, then click **Open** again. (This is normal for software that is not from the App Store.)
3. A Terminal window opens and sets everything up. This takes a few minutes and needs internet. If it says Python is missing,
   install it from python.org (download the macOS installer, open it, then double-click `SynthLayer.command` again).
4. Your web browser opens SynthLayer. **Keep the Terminal window open while you use it; close it to stop.**

The app runs on your computer only: it cannot be opened from other computers, and it sends nothing anywhere by itself.
Problems? In Terminal, run `synthlayer doctor` (or ask whoever gave you SynthLayer to run it).

## 2. Try it with the demo data (5 minutes)
Tick **Use demo data**, click **Build privacy layer**, then look at the three tabs:
- **Profile**: how each column is treated. Names, emails and IDs are replaced with fake values.
- **Synthetic data and fidelity**: the fake data and its report card (see section 4).
- **Ask a question**: type a question; you see *exactly* what would be sent to the AI before anything is sent.
  To really ask, paste an Anthropic API key in the sidebar. Without a key you can still do everything else.

## 3. Use your own data
1. Export your data as a **CSV or Excel file** (one table per file, or one Excel sheet per table).
2. Upload it and open **Data check (read this first)**. It tells you in plain English what is wrong or odd: too few rows, empty
   columns, numbers stored as text (SynthLayer fixes these), and which columns it treats as personal data.
3. **Check the personal-data list yourself.** Anything personal that is *not* listed will be learned from, and could leak.
   If a personal column is missing from the list, remove that column from your file and start again.
4. Several linked tables (for example customers, orders, order lines)? Upload them together. SynthLayer finds the links
   (for example `orders.customer_id -> customers.customer_id`); fix the list if it guessed wrong.
5. Choose what you will do with the fake data:
   - *Let a cloud AI analyse my data*: the fake table stays on your computer. Best accuracy.
   - *Export or share the synthetic data*: stricter privacy settings. Use this if the fake file will leave your hands.

## 4. Reading the report card
| What you see | Good | Worry if |
|---|---|---|
| Fidelity /100 | 85 or more ("high") | under 70 ("low"): do not trust answers from the fake data |
| Fake-vs-real classifier AUC | close to 0.50 (a model cannot tell them apart) | above 0.75 |
| Business answers within 10% | most checks pass | few pass (small groups are naturally noisy) |
| Privacy attacks / shadow test | "none detected" or "small effect" | "moderate" or "strong leakage": do not share the synthetic file |

What to try if scores are low: more rows; fewer, more relevant columns; remove free-text columns; link tables instead of
flattening them; for sharing, accept the lower fidelity of the privacy-first setting.
**None of this proves privacy.** Never describe the output as "anonymous" or "GDPR compliant" without independent testing.

## 5. Your own KPIs: the most convincing test
The AI is not needed for this. Write the 5 to 10 questions the business really asks, as SQL, and run:
```
synthlayer kpi yourfile.csv --sql my_kpis.sql        # or use the "Check your own KPI queries" box in the app
```
Format (see `examples/loans_kpis.sql`): a line `-- name: Margin by category`, then the query. The table is called `data`
(or by its own name when you load linked tables). The report says, for each KPI, how far the synthetic answer is from the real
one. "3 of 5 within 10% and the rest within 15%" is a result you can show a customer.

## 6. Running a real trial with a business (checklist)
- **Permission first.** Get written agreement to use their data, and run everything on *their* computer or one they control.
  Do not copy their data elsewhere. Use an NDA if they ask for one.
- Ask them for their top 5 to 10 questions (KPIs) *before* you look at any results. Write the queries; do not tune the tool to them.
- Run the Data check and fix what it reports. Build the layer. Run the KPI check. Save the report.
- **Show them the report, not their data.** Record: fidelity, classifier AUC, KPI table, what the AI was shown (the preview),
  the audit log (`~/.synthlayer/audit.jsonl`).
- Ask: would they pay to ask an AI questions about this data if it never left their computer? What would they pay? What stopped
  them doing it before? Their answers matter more than any score.
- Do not promise: anonymity, compliance, or that the AI's answers are right (the AI can write a wrong query; the tool shows
  you the query and the real result so you can check).

## 7. Updating and removing
- **Update:** replace the folder with the new one and double-click `SynthLayer.command`; it reinstalls automatically.
- **Remove:** delete the SynthLayer folder and the hidden folder `~/.synthlayer`. That folder also holds the audit log
  of everything sent to an AI, so keep it if you need the record.

## Not done yet (be honest with customers)
No Windows launcher, no signed Mac app, no differential privacy, no many-to-many links, and the live AI connections have
only been tested against a simulated server.
