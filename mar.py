import marimo

__generated_with = "0.19.6"
app = marimo.App(width="full")


@app.cell
def _(mo):
    mo.md(r"""
    # Header
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## subheader
    """)
    return


@app.cell
def _():
    import marimo as mo
    return (mo,)


@app.cell
def _(mo):
    array = mo.ui.array([mo.ui.slider(1, 10), mo.ui.text(), mo.ui.date()])
    array
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 2nd sub
    """)
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
