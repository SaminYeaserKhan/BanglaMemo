# BanglaMemo

A money tracker for people and households in Bangladesh: users say what they spent or earned, in Bangla, English or a mix, and the app keeps the record. (The business section will be a separate context with its own glossary.)

## Language

### Money

**Transaction**:
One movement of money: one amount, in one **Currency**, on one date, in one **Category**. It is either an **Expense** or an **Income**, and belongs to exactly one owner: a **User** (personal, seen only by them) or a **Household** (seen by all its **Members**).
_Avoid_: Entry, record, item

**Expense**:
A **Transaction** where money goes out, optionally at a **Store**.
_Avoid_: Spend, purchase, cost, payment

**Income**:
A **Transaction** where money comes in, such as a salary or a gift. A **User** can choose not to track Income at all.
_Avoid_: Earning, revenue, deposit

**Line Item**:
One row of an **Expense**: what was bought, how many, and at what price. Optional; usually present only when the Expense came from a **Receipt**.
_Avoid_: Item, product, row

**Category**:
The kind of **Transaction** (e.g. Groceries, Transport, Salary). Every Transaction has exactly one; **Expenses** and **Incomes** have separate sets of Categories.
_Avoid_: Tag, type, label

**Store**:
The shop or business an **Expense** was paid to.
_Avoid_: Shop, merchant, vendor, seller

**Currency**:
The money a **Transaction** was in: Bangladeshi Taka (৳, BDT) or US Dollar ($, USD). Totals are kept separately per Currency, never mixed.

### Planning

**Budget**:
A monthly spending limit for one **Category**, or for all **Expenses**, belonging to a **User** or a **Household**.
_Avoid_: Limit, cap, allowance

**Savings Goal**:
A target amount to set aside by a date, such as "Eid shopping: ৳20,000 by March".
_Avoid_: Target, fund, pot

### Capture

**Dictation**:
One recording of the user speaking, which proposes one or more **Transactions**. When everything in it is clear they are saved at once; anything missing or unclear becomes a **Draft**.
_Avoid_: Voice note, voice entry, command, utterance

**Draft**:
A proposed **Transaction** that cannot be saved until the user answers or checks something: from a **Dictation** when a detail is missing or unclear, and from every **Scan**. It stays until confirmed or discarded; it never expires.
_Avoid_: Pending transaction, suggestion

**Receipt**:
The paper slip a **Store** gives for a purchase, and the photo of it the user takes.
_Avoid_: Memo, bill, invoice, slip

**Scan**:
Reading one **Receipt** photo to propose a **Draft**.
_Avoid_: OCR, extraction, upload

### People

**User**:
A person with their own sign-in. Their personal **Transactions** are visible only to them.
_Avoid_: Account, customer, profile

**Household**:
A group of **Users** who share money, such as a family. Its **Transactions** are visible to, and editable by, all its **Members**, who are all equal. Costs are never split or settled between Members. A Household ends, with its Transactions, when its last Member leaves.
_Avoid_: Family, group, shared account, team

**Member**:
A **User** who belongs to a **Household**. Each Household **Transaction** names the Member it belongs to; when a Member leaves, their Transactions stay, shown as a former Member's.
_Avoid_: Participant, housemate, payer

### Plans

**Plan**:
What a **User** is entitled to: their monthly **AI Allowance** and how capable the models serving them are. There is a free Plan and a paid Plan.
_Avoid_: Tier, subscription, package

**AI Allowance**:
How many **Dictations** and **Scans** a **Plan** gives a **User** per month, each counting as one. When it runs out, the User can still add **Transactions** by hand.
_Avoid_: Quota, credits, limit, Scan Allowance
