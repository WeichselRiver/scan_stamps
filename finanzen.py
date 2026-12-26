import marimo

__generated_with = "0.19.6"
app = marimo.App(width="medium")

with app.setup:
    import marimo as mo
    DATA_FILE = 'finance_data.json'

    def load_data():
        if not os.path.exists(DATA_FILE):
            return {"transactions": [], "recurring": []}
        try:
            with open(DATA_FILE, 'r') as f:
                return json.load(f)
        except json.JSONDecodeError:
            return {"transactions": [], "recurring": []}

    def save_data(data):
        with open(DATA_FILE, 'w') as f:
            json.dump(data, f, indent=4)


@app.cell
def header():
    mo.md("""
    # 💰 Mein Finanz-Dashboard (Polars Edition)
    Verwalte deine **einmaligen Transaktionen** und **wiederkehrenden Fixkosten**.
    """)
    return


@app.cell
def forms():
    # Formular für Einmalige Transaktionen
    trans_amount = mo.ui.number(label="Betrag (€)", step=0.01, value=0.0)
    trans_desc = mo.ui.text(label="Beschreibung")
    trans_cat = mo.ui.dropdown(
        options=["Allgemein", "Lebensmittel", "Gehalt", "Freizeit", "Wohnen"], 
        value="Allgemein", 
        label="Kategorie"
    )

    trans_form = mo.ui.form(
        element=mo.hstack([trans_amount, trans_desc, trans_cat], gap=1),
        label="➕ Neue Transaktion buchen",
        clear_on_submit=True,
        bordered=True
    )

    # Formular für Wiederkehrende Posten
    fix_amount = mo.ui.number(label="Betrag (€)", step=0.01, value=0.0)
    fix_desc = mo.ui.text(label="Beschreibung")
    fix_period = mo.ui.dropdown(
        options=["monatlich", "jährlich"], 
        value="monatlich", 
        label="Intervall"
    )

    fix_form = mo.ui.form(
        element=mo.hstack([fix_amount, fix_desc, fix_period], gap=1),
        label="🔄 Wiederkehrenden Posten anlegen",
        clear_on_submit=True,
        bordered=True
    )
    return fix_form, trans_form


@app.cell
def logic(datetime, fix_form, trans_form):
    current_data = load_data()
    message = ""

    # Logik für Transaktionen
    if trans_form.value:
        entry = {
            "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "amount": trans_form.value[0],
            "description": trans_form.value[1],
            "category": trans_form.value[2]
        }
        current_data["transactions"].append(entry)
        save_data(current_data)
        message = f"✅ Gebucht: {entry['description']} ({entry['amount']}€)"

    # Logik für Fixkosten
    if fix_form.value:
        entry = {
            "amount": fix_form.value[0],
            "description": fix_form.value[1],
            "period": fix_form.value[2]
        }
        current_data["recurring"].append(entry)
        save_data(current_data)
        message = f"✅ Fixposten angelegt: {entry['description']}"

    updated_data = load_data()
    return message, updated_data


@app.cell
def feedback(message):
    mo.callout(message, kind="success") if message else None
    return


@app.cell
def statistics(updated_data):
    tx_list = updated_data.get("transactions", [])
    rec_list = updated_data.get("recurring", [])

    total_balance = sum(t['amount'] for t in tx_list)
    monthly_fixed = sum(r['amount'] for r in rec_list if r['period'] == 'monatlich')

    kpi_balance = mo.ui.number(
        value=total_balance, 
        label="Aktueller Kontostand", 
        disabled=True
    )

    kpi_cashflow = mo.ui.number(
        value=monthly_fixed, 
        label="Monatlicher Cashflow (Fix)", 
        disabled=True
    )

    mo.hstack([kpi_balance, kpi_cashflow], justify="start", gap=2)
    return rec_list, tx_list


@app.cell
def tables(pl, rec_list, tx_list):
    # --- ÄNDERUNG: Verwendung von Polars ---

    # 1. Transaktionen Tabelle
    if tx_list:
        df_trans = pl.DataFrame(tx_list)
        # Polars Syntax: sort("spalte", descending=True)
        df_trans = df_trans.sort("date", descending=True)
        trans_table = mo.ui.table(df_trans, label="📝 Historie Transaktionen", selection=None)
    else:
        df_trans = pl.DataFrame()
        trans_table = mo.md("_Noch keine Transaktionen vorhanden._")

    # 2. Fixkosten Tabelle
    if rec_list:
        df_fix = pl.DataFrame(rec_list)
        fix_table = mo.ui.table(df_fix, label="🔄 Deine Fixkosten", selection=None)
    else:
        df_fix = pl.DataFrame()
        fix_table = mo.md("_Noch keine Fixkosten angelegt._")

    mo.vstack([
        mo.md("### Übersicht"),
        mo.tabs({
            "Transaktionen": trans_table,
            "Fixkosten": fix_table
        })
    ])
    return


if __name__ == "__main__":
    app.run()
