import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

st.set_page_config(page_title="Retail Sales Dashboard", layout="wide")

# ---------- Helpers ----------
@st.cache_data
def read_csv_safely(path: str) -> pd.DataFrame:
    # Try UTF-8 first, then fall back to Windows-1252 and latin1
    encodings = ["utf-8", "cp1252", "latin1"]
    last_err = None
    for enc in encodings:
        try:
            return pd.read_csv(path, encoding=enc)
        except Exception as e:
            last_err = e
    raise last_err

@st.cache_data
def load_data(path: str = "data.csv") -> pd.DataFrame:
    df = read_csv_safely(path)
    # Basic normalisation for the Online Retail schema
    # (Works even if some columns are missing)
    if "InvoiceDate" in df.columns:
        # UCI Online Retail is M/D/Y, so dayfirst=False
        df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce", dayfirst=False)
    if "Quantity" in df.columns and "UnitPrice" in df.columns:
        df["TotalPrice"] = df["Quantity"] * df["UnitPrice"]
    # Cancellations/credit notes often start with 'C'
    if "InvoiceNo" in df.columns:
        df["IsCancel"] = df["InvoiceNo"].astype(str).str.startswith("C")
    else:
        df["IsCancel"] = False
    return df

def kpi_tile(label, value, help_text=None):
    st.metric(label, value, help=help_text)

# ---------- UI ----------
st.title("📊 Retail Sales Dashboard")
st.caption("Interactive exploration with filters, KPIs, and charts")

# Sidebar
st.sidebar.header("Filters")
data_path = st.sidebar.text_input("CSV file path", value="data.csv")

# Load data (show a friendly error if not found)
try:
    df = load_data(data_path)
except Exception as e:
    st.error(f"Could not load file `{data_path}`.\n\n{e}")
    st.stop()

# Optional: show basic info
with st.expander("Dataset preview & info", expanded=False):
    st.write(df.head(20))
    st.write("Shape:", df.shape)
    st.write("Columns:", list(df.columns))

# Build filter options safely
has_country = "Country" in df.columns
has_cust = "CustomerID" in df.columns
has_date = "InvoiceDate" in df.columns
has_desc = "Description" in df.columns

# Filter: date range
if has_date and df["InvoiceDate"].notna().any():
    min_date = df["InvoiceDate"].min()
    max_date = df["InvoiceDate"].max()
    date_range = st.sidebar.date_input(
        "Date range",
        value=(min_date.date(), max_date.date()),
        min_value=min_date.date(),
        max_value=max_date.date()
    )
else:
    date_range = None

# Filter: Country
if has_country:
    countries_all = sorted(df["Country"].dropna().unique().tolist())
    countries_sel = st.sidebar.multiselect(
        "Country", countries_all, default=countries_all[:1] if countries_all else []
    )
else:
    countries_sel = None

# Filter: Customer
if has_cust:
    cust_all = sorted(pd.Series(df["CustomerID"].dropna().astype(str).unique()).tolist())
    cust_sel = st.sidebar.multiselect("CustomerID (optional)", cust_all, default=[])
else:
    cust_sel = None

# Filter: Product contains text
prod_query = st.sidebar.text_input("Product contains (Description)", value="")

# Exclude cancellations/credit notes
exclude_cancel = st.sidebar.checkbox("Exclude cancellations/credit notes", value=True)

# Apply filters
filtered = df.copy()

if exclude_cancel and "IsCancel" in filtered.columns:
    filtered = filtered[~filtered["IsCancel"]]

if has_country and countries_sel:
    filtered = filtered[filtered["Country"].isin(countries_sel)]

if has_cust and cust_sel:
    # CustomerID may be float; compare as string to match UI list
    filtered = filtered[filtered["CustomerID"].astype(str).isin(cust_sel)]

if has_date and isinstance(date_range, (list, tuple)) and len(date_range) == 2:
    start_dt = pd.to_datetime(date_range[0])
    end_dt = pd.to_datetime(date_range[1]) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
    filtered = filtered[(filtered["InvoiceDate"] >= start_dt) & (filtered["InvoiceDate"] <= end_dt)]

if has_desc and prod_query.strip():
    filtered = filtered[filtered["Description"].astype(str).str.contains(prod_query, case=False, na=False)]

# Guard if empty
if filtered.empty:
    st.warning("No rows match your current filters.")
    st.stop()

# ---------- KPIs ----------
col1, col2, col3, col4 = st.columns(4)
total_revenue = filtered["TotalPrice"].sum() if "TotalPrice" in filtered.columns else np.nan
total_qty = filtered["Quantity"].sum() if "Quantity" in filtered.columns else np.nan
orders = filtered["InvoiceNo"].nunique() if "InvoiceNo" in filtered.columns else np.nan

if "InvoiceNo" in filtered.columns and "TotalPrice" in filtered.columns:
    order_values = filtered.groupby("InvoiceNo", dropna=False)["TotalPrice"].sum()
    aov = order_values.mean()
    items_per_order = (filtered.groupby("InvoiceNo")["Quantity"].sum()).mean() if "Quantity" in filtered.columns else np.nan
else:
    aov = np.nan
    items_per_order = np.nan

with col1:
    kpi_tile("💰 Total Sales", f"${total_revenue:,.2f}")
with col2:
    kpi_tile("🧾 Orders", f"{orders:,}")
with col3:
    kpi_tile("📦 Total Quantity", f"{int(total_qty):,}" if pd.notna(total_qty) else "—")
with col4:
    kpi_tile("🏷️ Avg Order Value", f"${aov:,.2f}" if pd.notna(aov) else "—", help_text="Mean revenue per invoice")

# ---------- Charts ----------
st.subheader("Trend")
if has_date and "TotalPrice" in filtered.columns:
    time_series = (
        filtered
        .set_index("InvoiceDate")
        .sort_index()
        .resample("D")["TotalPrice"].sum()
    )
    st.line_chart(time_series, height=280)
else:
    st.info("No date column available to plot time trend.")

colA, colB = st.columns(2)

with colA:
    st.markdown("**Top 10 Products by Sales**")
    if has_desc and "TotalPrice" in filtered.columns:
        top_products = (
            filtered.groupby("Description", dropna=False)["TotalPrice"]
            .sum()
            .sort_values(ascending=False)
            .head(10)
        )
        st.bar_chart(top_products)
    else:
        st.info("Product description or TotalPrice not available.")

with colB:
    st.markdown("**Sales by Country**")
    if has_country and "TotalPrice" in filtered.columns:
        country_sales = (
            filtered.groupby("Country", dropna=False)["TotalPrice"]
            .sum()
            .sort_values(ascending=False)
            .head(20)
        )
        st.bar_chart(country_sales)
    else:
        st.info("Country or TotalPrice not available.")

colC, colD = st.columns(2)
with colC:
    st.markdown("**Top 10 Customers by Sales**")
    if has_cust and "TotalPrice" in filtered.columns:
        top_cust = (
            filtered.groupby("CustomerID", dropna=False)["TotalPrice"]
            .sum()
            .sort_values(ascending=False)
            .head(10)
        )
        st.bar_chart(top_cust)
    else:
        st.info("CustomerID or TotalPrice not available.")

with colD:
    st.markdown("**Correlation (Quantity, UnitPrice, TotalPrice)**")
    needed = [c for c in ["Quantity", "UnitPrice", "TotalPrice"] if c in filtered.columns]
    if len(needed) >= 2:
        corr = filtered[needed].corr()
        fig, ax = plt.subplots()
        ax.imshow(corr, aspect="auto")
        ax.set_xticks(range(len(corr.columns)))
        ax.set_xticklabels(corr.columns, rotation=45, ha="right")
        ax.set_yticks(range(len(corr.index)))
        ax.set_yticklabels(corr.index)
        for (i, j), val in np.ndenumerate(corr.values):
            ax.text(j, i, f"{val:.2f}", ha="center", va="center")
        st.pyplot(fig, clear_figure=True)
    else:
        st.info("Not enough numeric columns to compute correlation.")

# ---------- Data download ----------
st.subheader("Download filtered data")
st.download_button(
    "Download CSV",
    data=filtered.to_csv(index=False).encode("utf-8"),
    file_name="filtered_data.csv",
    mime="text/csv",
)
st.caption("Tip: Use the sidebar to refine filters before downloading.")
