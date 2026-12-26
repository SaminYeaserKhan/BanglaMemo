# BanglaMemo

An expense tracker for people in Bangladesh that turns photos of receipts (handwritten Bangla or printed English) into a record of what they spent.

## Language

### Spending

**Expense**:
One purchase: one amount, in one **Currency**, on one date, at one **Store**, in one **Category**. It belongs to exactly one owner: a **User** (a personal Expense, seen only by them) or a **Household** (seen by all its **Members**). Only confirmed Expenses count in summaries.
_Avoid_: Transaction, purchase, spend, entry

**Line Item**:
One row of an **Expense**: what was bought, how many, and at what price. Optional: present when the Expense came from a **Receipt**, usually absent otherwise.
_Avoid_: Item, product, row

**Category**:
The kind of spending an **Expense** belongs to (e.g. Groceries, Clothing). Every Expense has exactly one.
_Avoid_: Tag, type, label

**Store**:
The shop or business an **Expense** was paid to, as named on the **Receipt** or by the user.
_Avoid_: Shop, merchant, vendor, seller

**Currency**:
The money an **Expense** was paid in: Bangladeshi Taka (৳, BDT) or US Dollar ($, USD). The amount recorded is the one on the **Receipt**; totals are kept separately per Currency, never mixed.

### Capture

**Receipt**:
The paper slip a **Store** gives for a purchase, and the photo of it the user takes.
_Avoid_: Memo, bill, invoice, slip

**Scan**:
Reading one **Receipt** photo to propose a **Draft**.
_Avoid_: OCR, extraction, upload

**Draft**:
A proposed **Expense** that the user has not confirmed yet. It comes from a **Scan** (and later from voice entry); the user checks and corrects it, and confirming it creates the Expense. A Draft stays until it is confirmed or discarded; it never expires.
_Avoid_: Pending expense, suggestion, unconfirmed expense

### People

**User**:
A person with their own sign-in. Their personal **Expenses** are visible only to them.
_Avoid_: Account, customer, profile

**Household**:
A group of **Users** who share spending, such as a family. Its **Expenses** are visible to, and editable by, all its **Members**, who are all equal. Costs are never split or settled between Members. A Household ends, with its Expenses, when its last Member leaves.
_Avoid_: Family, group, shared account, team

**Member**:
A **User** who belongs to a **Household**. When a Member leaves, the Expenses they paid stay in the Household, with the **Payer** shown as a former Member.
_Avoid_: Participant, housemate

**Payer**:
The **Member** who paid for a **Household**'s **Expense**.
_Avoid_: Spender, buyer, owner

### Plans

**Plan**:
What a **User** is entitled to: how many **Scans** they get each month and how capable the model that reads them is. There is a free Plan and a paid Plan.
_Avoid_: Tier, subscription, package

**Scan Allowance**:
The number of **Scans** a **Plan** gives a **User** per month. When it runs out, the User can still add **Expenses** by hand.
_Avoid_: Quota, credits, limit
