from pathlib import Path
import zipfile

import pandas as pd
import plotly.express as px
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
SOURCE_ARCHIVE = ROOT / "data" / "eda_source" / "olist_cleaned_source.zip"

TABLE_FILES = {
    "Orders": "orders_clean.csv",
    "Order items": "order_items_clean.csv",
    "Products": "products_clean.csv",
    "Reviews": "reviews_clean.csv",
    "Customers": "customers_clean.csv",
    "Sellers": "sellers_clean.csv",
    "Payments": "payments_clean.csv",
}

TABLE_GRAINS = {
    "Orders": "One record per order: status and purchase/delivery dates.",
    "Order items": "One record per purchased line item: product, seller, item price, freight.",
    "Products": "One record per product: category and physical product attributes.",
    "Reviews": "One record per review: score, comments, and review timestamps.",
    "Customers": "One record per customer: city and Brazilian state.",
    "Sellers": "One record per seller: city and Brazilian state.",
    "Payments": "One record per payment: type, installments, and amount.",
}

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


@st.cache_data(show_spinner="Loading the bundled cleaned Olist tables…")
def load_tables(archive_path: str, archive_mtime_ns: int) -> dict[str, pd.DataFrame]:
    """Read the seven cleaned CSV tables in the supplied source archive."""
    del archive_mtime_ns  # A cache-key input so a replaced archive is reloaded.
    loaded: dict[str, pd.DataFrame] = {}
    with zipfile.ZipFile(archive_path) as source:
        available = set(source.namelist())
        for label, filename in TABLE_FILES.items():
            if filename not in available:
                raise FileNotFoundError(f"{filename} is missing from the source archive")
            with source.open(filename) as csv_file:
                loaded[label] = pd.read_csv(csv_file, encoding="utf-8-sig", low_memory=False)
    return loaded


@st.cache_data(show_spinner="Preparing interactive EDA summaries…")
def prepare_eda(archive_path: str, archive_mtime_ns: int) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    tables = load_tables(archive_path, archive_mtime_ns)
    orders = tables["Orders"].copy()
    items = tables["Order items"].copy()
    products = tables["Products"].copy()
    reviews = tables["Reviews"].copy()
    payments = tables["Payments"].copy()
    customers = tables["Customers"]

    order_date = pd.to_datetime(orders.get("order_purchase_timestamp"), errors="coerce")
    orders["_purchase_date"] = order_date
    valid_orders = orders.loc[order_date.notna()].copy()

    status = (
        orders["order_status"].fillna("Missing").value_counts(dropna=False)
        .rename_axis("order_status").reset_index(name="orders")
    ) if "order_status" in orders else pd.DataFrame(columns=["order_status", "orders"])

    daily = valid_orders.assign(date=valid_orders["_purchase_date"].dt.floor("D"))
    daily = daily.groupby("date", as_index=False).agg(orders=("order_id", "nunique"))
    monthly = valid_orders.assign(month=valid_orders["_purchase_date"].dt.to_period("M").astype(str))
    monthly_orders = monthly.groupby("month", as_index=False).agg(orders=("order_id", "nunique"))
    weekday = (
        valid_orders["_purchase_date"].dt.day_name().value_counts().reindex(WEEKDAYS, fill_value=0)
        .rename_axis("weekday").reset_index(name="orders")
    )
    hourly = (
        valid_orders["_purchase_date"].dt.hour.value_counts().reindex(range(24), fill_value=0)
        .rename_axis("hour").reset_index(name="orders")
    )

    items["price"] = pd.to_numeric(items.get("price"), errors="coerce")
    items["freight_value"] = pd.to_numeric(items.get("freight_value"), errors="coerce")
    product_sales = (
        items.groupby("product_id", as_index=False)
        .agg(units_sold=("order_item_id", "count"), item_gmv_brl=("price", "sum"))
        .nlargest(20, "units_sold")
        .sort_values("units_sold")
    )

    category_column = "product_category_name_english"
    if category_column not in products:
        category_column = "product_category_name"
    if category_column in products:
        item_categories = items.merge(products[["product_id", category_column]], on="product_id", how="left")
        item_categories[category_column] = item_categories[category_column].fillna("Unknown")
        category_sales = (
            item_categories.groupby(category_column, as_index=False)
            .agg(units_sold=("order_item_id", "count"), item_gmv_brl=("price", "sum"))
        )
    else:
        item_categories = items.assign(product_category="Unknown")
        category_column = "product_category"
        category_sales = pd.DataFrame(columns=[category_column, "units_sold", "item_gmv_brl"])
    top_categories = category_sales.nlargest(20, "units_sold").sort_values("units_sold")

    scatter = items[["price", "freight_value"]].dropna()
    if len(scatter) > 8000:
        scatter = scatter.sample(n=8000, random_state=42)

    price_variation = (
        items.groupby("product_id", as_index=False)
        .agg(min_price=("price", "min"), max_price=("price", "max"))
    )
    price_variation["price_range"] = price_variation["max_price"] - price_variation["min_price"]

    if "customer_state" in customers and "customer_id" in orders:
        customer_orders = orders.merge(customers[["customer_id", "customer_state"]], on="customer_id", how="left")
        state_orders = (
            customer_orders.groupby("customer_state", as_index=False)
            .agg(orders=("order_id", "nunique"))
            .sort_values("orders")
        )
    else:
        state_orders = pd.DataFrame(columns=["customer_state", "orders"])

    review_scores = pd.to_numeric(reviews.get("review_score"), errors="coerce")
    score_counts = (
        review_scores.value_counts().reindex([1, 2, 3, 4, 5], fill_value=0)
        .rename_axis("review_score").reset_index(name="reviews")
    )
    text_length = pd.to_numeric(reviews.get("review_text_length"), errors="coerce")
    if "has_text" in reviews:
        has_text = reviews["has_text"].astype(str).str.strip().str.lower().isin({"true", "1", "yes"})
        text_lengths = text_length.loc[has_text & text_length.notna()]
    else:
        text_lengths = text_length.loc[text_length.notna() & text_length.gt(0)]

    payment_type = (
        payments["payment_type"].fillna("Missing").value_counts()
        .rename_axis("payment_type").reset_index(name="payments")
    ) if "payment_type" in payments else pd.DataFrame(columns=["payment_type", "payments"])
    installments = pd.to_numeric(payments.get("payment_installments"), errors="coerce")
    installment_counts = (
        installments.value_counts().sort_index().rename_axis("installments")
        .reset_index(name="payments")
    )

    delay = pd.DataFrame(columns=["order_id", "delivery_delay_days"])
    required_dates = {"order_id", "order_delivered_customer_date", "order_estimated_delivery_date"}
    if required_dates.issubset(orders.columns):
        delivered = pd.to_datetime(orders["order_delivered_customer_date"], errors="coerce")
        estimated = pd.to_datetime(orders["order_estimated_delivery_date"], errors="coerce")
        delay = orders[["order_id"]].copy()
        delay["delivery_delay_days"] = (delivered - estimated).dt.total_seconds() / 86400
        delay = delay.dropna(subset=["delivery_delay_days"])

    delay_by_score = pd.DataFrame(columns=["review_score", "average_delay_days"])
    if not delay.empty and "review_score" in reviews:
        delay_by_score = (
            reviews[["order_id", "review_score"]].merge(delay, on="order_id", how="inner")
            .groupby("review_score", as_index=False)
            .agg(average_delay_days=("delivery_delay_days", "mean"))
        )

    dated_items = items.merge(
        orders[["order_id", "_purchase_date"]], on="order_id", how="left"
    ).dropna(subset=["_purchase_date"])
    dated_items["month"] = dated_items["_purchase_date"].dt.to_period("M").astype(str)
    monthly_sales = (
        dated_items.groupby("month", as_index=False)
        .agg(item_gmv_brl=("price", "sum"), units_sold=("order_item_id", "count"))
    )

    category_time = dated_items.merge(
        item_categories[["product_id", category_column]].drop_duplicates("product_id"),
        on="product_id", how="left",
    )
    category_time[category_column] = category_time[category_column].fillna("Unknown")
    monthly_category = (
        category_time.groupby(["month", category_column], as_index=False)
        .agg(units_sold=("order_item_id", "count"))
    )

    inventory = []
    for name, frame in tables.items():
        cells = frame.shape[0] * frame.shape[1]
        missing = int(frame.isna().sum().sum())
        inventory.append(
            {
                "Table": name,
                "Records": len(frame),
                "Fields": frame.shape[1],
                "Missing cells": missing,
                "Missing (%)": 100 * missing / cells if cells else 0.0,
                "Exact duplicate rows": int(frame.duplicated().sum()),
                "Record grain": TABLE_GRAINS[name],
            }
        )

    summaries = {
        "inventory": pd.DataFrame(inventory),
        "status": status,
        "daily_orders": daily,
        "monthly_orders": monthly_orders,
        "weekday_orders": weekday,
        "hourly_orders": hourly,
        "top_products": product_sales,
        "category_sales": top_categories,
        "price_scatter": scatter,
        "price_variation": price_variation,
        "state_orders": state_orders,
        "review_scores": score_counts,
        "review_text_lengths": pd.DataFrame({"review_text_length": text_lengths}),
        "payment_type": payment_type,
        "installments": installment_counts,
        "delivery_delay": delay,
        "delay_by_score": delay_by_score,
        "monthly_sales": monthly_sales,
        "monthly_category": monthly_category,
        "category_column": pd.DataFrame({"category_column": [category_column]}),
    }
    return tables, summaries


def _histogram(frame: pd.DataFrame, column: str, title: str, x_label: str, key: str) -> None:
    values = pd.to_numeric(frame[column], errors="coerce").dropna()
    if values.empty:
        st.info("No usable values are available for this chart.")
        return
    high = float(values.quantile(0.99))
    chart = px.histogram(
        x=values,
        nbins=70,
        range_x=[min(0.0, float(values.min())), high],
        labels={"x": x_label, "y": "Records"},
        title=title,
    )
    st.plotly_chart(chart, use_container_width=True, key=key)
    st.caption("The horizontal axis is clipped at the 99th percentile so the main distribution is easier to inspect.")


def render() -> None:
    st.set_page_config(page_title="Dataset Overview & Analysis", page_icon="📊", layout="wide")
    st.title("Dataset Overview & Analysis")
    st.write(
        "Explore what the Olist marketplace dataset contains, how its tables are structured, "
        "and what the recorded orders, products, reviews, payments, and deliveries look like."
    )

    if not SOURCE_ARCHIVE.is_file():
        st.error(
            "The cleaned source tables are not available in this project copy. Expected "
            f"`{SOURCE_ARCHIVE.relative_to(ROOT)}`."
        )
        st.stop()

    try:
        tables, data = prepare_eda(str(SOURCE_ARCHIVE), SOURCE_ARCHIVE.stat().st_mtime_ns)
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        st.error(f"Could not read the bundled source dataset: {exc}")
        st.stop()

    a, b, c, d = st.columns(4)
    a.metric("Cleaned source tables", len(tables))
    b.metric("Orders", f"{len(tables['Orders']):,}")
    c.metric("Order items", f"{len(tables['Order items']):,}")
    d.metric("Reviews", f"{len(tables['Reviews']):,}")

    st.subheader("Dataset inventory")
    st.dataframe(
        data["inventory"],
        use_container_width=True,
        hide_index=True,
        column_config={"Missing (%)": st.column_config.NumberColumn(format="%.2f%%")},
    )
    st.caption(
        "Each table has a different record grain, so table row counts are not additive. "
        "Some missing values are expected, such as blank review comments and delivery dates "
        "that do not apply to every order."
    )
    st.info(
        "This project copy includes the seven cleaned CSV tables from your supplied `archive.zip`. "
        "The original project ZIP had derived Module 1–3 artifacts but no source tables. "
        "The EDA notebook refers to a nine-table raw Kaggle source; this cleaned archive does not "
        "include separate geolocation or category-translation tables. The charts below describe "
        "the seven bundled cleaned tables."
    )

    overview_tab, orders_tab, product_tab, customer_tab, payment_tab, explore_tab = st.tabs(
        ["Overview", "Orders & sales", "Products & logistics", "Customers, reviews & delivery", "Payments", "Inspect a table"]
    )

    with overview_tab:
        st.subheader("Order status")
        status = data["status"]
        if status.empty:
            st.info("No order status values are available.")
        else:
            chart = px.bar(
                status.sort_values("orders"),
                x="order_status", y="orders", color="order_status",
                labels={"order_status": "Order status", "orders": "Orders"},
                title="Order status distribution",
            )
            chart.update_layout(showlegend=False)
            st.plotly_chart(chart, use_container_width=True, key="eda_order_status")
        st.caption("This is the status mix in the cleaned orders table, not a measure of fulfilled demand.")

    with orders_tab:
        st.subheader("Order timing")
        col1, col2 = st.columns(2)
        with col1:
            chart = px.line(data["daily_orders"], x="date", y="orders", title="Daily order volume", markers=False)
            st.plotly_chart(chart, use_container_width=True, key="eda_daily_orders")
        with col2:
            chart = px.line(data["monthly_orders"], x="month", y="orders", title="Monthly order volume", markers=True)
            st.plotly_chart(chart, use_container_width=True, key="eda_monthly_orders")

        col1, col2 = st.columns(2)
        with col1:
            chart = px.bar(data["weekday_orders"], x="weekday", y="orders", title="Orders by day of week")
            st.plotly_chart(chart, use_container_width=True, key="eda_weekday_orders")
        with col2:
            chart = px.line(data["hourly_orders"], x="hour", y="orders", title="Orders by hour of day", markers=True)
            chart.update_xaxes(dtick=1)
            st.plotly_chart(chart, use_container_width=True, key="eda_hourly_orders")

        st.subheader("Sales over time")
        sales = data["monthly_sales"]
        col1, col2 = st.columns(2)
        with col1:
            chart = px.line(sales, x="month", y="item_gmv_brl", title="Monthly item GMV (R$)", markers=True)
            st.plotly_chart(chart, use_container_width=True, key="eda_monthly_revenue")
        with col2:
            chart = px.line(sales, x="month", y="units_sold", title="Monthly units sold", markers=True)
            st.plotly_chart(chart, use_container_width=True, key="eda_monthly_units")
        st.caption("Item GMV sums the item price field and excludes freight; it is an exploratory transaction total.")

        st.subheader("Monthly sales for leading categories")
        monthly_category = data["monthly_category"]
        category_column = data["category_column"].iloc[0, 0]
        top_n = st.slider("Categories in trend chart", min_value=3, max_value=10, value=10, key="eda_top_category_count")
        leading = data["category_sales"].nlargest(top_n, "units_sold")[category_column].tolist()
        trend = monthly_category.loc[monthly_category[category_column].isin(leading)]
        chart = px.line(
            trend, x="month", y="units_sold", color=category_column, markers=True,
            labels={category_column: "Product category", "month": "Purchase month", "units_sold": "Units sold"},
            title=f"Monthly unit trends for the top {top_n} categories",
        )
        st.plotly_chart(chart, use_container_width=True, key="eda_category_trends")

    with product_tab:
        st.subheader("Product and category demand")
        col1, col2 = st.columns(2)
        with col1:
            products_top = data["top_products"].copy()
            products_top["product_label"] = products_top["product_id"].astype(str).str.slice(0, 10)
            chart = px.bar(
                products_top, x="units_sold", y="product_label", orientation="h",
                hover_data={"item_gmv_brl": ":,.2f", "product_id": True},
                labels={"product_label": "Product ID", "units_sold": "Units sold"},
                title="Top 20 products by units sold",
            )
            st.plotly_chart(chart, use_container_width=True, key="eda_top_products")
        with col2:
            chart = px.bar(
                data["category_sales"], x="units_sold", y=category_column, orientation="h",
                labels={category_column: "Product category", "units_sold": "Units sold"},
                title="Top product categories by units sold",
            )
            st.plotly_chart(chart, use_container_width=True, key="eda_top_categories")

        st.subheader("Price and freight")
        col1, col2 = st.columns(2)
        with col1:
            _histogram(tables["Order items"], "price", "Product item price distribution", "Item price (R$)", "eda_price_hist")
        with col2:
            _histogram(tables["Order items"], "freight_value", "Freight value distribution", "Freight value (R$)", "eda_freight_hist")

        scatter = data["price_scatter"]
        if scatter.empty:
            st.info("No usable item price and freight pairs are available.")
        else:
            chart = px.scatter(
                scatter, x="price", y="freight_value", opacity=0.32,
                range_x=[0, float(scatter["price"].quantile(0.99))],
                range_y=[0, float(scatter["freight_value"].quantile(0.99))],
                labels={"price": "Item price (R$)", "freight_value": "Freight value (R$)"},
                title="Item price versus freight value",
            )
            st.plotly_chart(chart, use_container_width=True, key="eda_price_freight")
            st.caption(f"Scatter plot uses a reproducible sample of {len(scatter):,} item lines; axes are clipped at the 99th percentile.")

        _histogram(data["price_variation"], "price_range", "Observed price range per product", "Maximum minus minimum item price (R$)", "eda_price_range")
        st.caption("Price variation is calculated from observed item prices for each product, not a time-adjusted catalog price.")

    with customer_tab:
        st.subheader("Customer geography")
        chart = px.bar(
            data["state_orders"], x="orders", y="customer_state", orientation="h",
            labels={"customer_state": "Customer state (UF)", "orders": "Orders"},
            title="Orders by customer state",
        )
        st.plotly_chart(chart, use_container_width=True, key="eda_state_orders")
        st.caption("State comes from the customer table joined to orders by customer_id.")

        st.subheader("Reviews")
        col1, col2 = st.columns(2)
        with col1:
            chart = px.bar(
                data["review_scores"], x="review_score", y="reviews", text="reviews",
                labels={"review_score": "Review score", "reviews": "Reviews"},
                title="Review score distribution",
            )
            st.plotly_chart(chart, use_container_width=True, key="eda_review_scores")
        with col2:
            _histogram(data["review_text_lengths"], "review_text_length", "Review text length", "Characters", "eda_review_length")

        st.subheader("Delivery experience")
        col1, col2 = st.columns(2)
        with col1:
            _histogram(data["delivery_delay"], "delivery_delay_days", "Delivery versus estimated date", "Days (positive = late)", "eda_delivery_delay")
        with col2:
            delay_score = data["delay_by_score"]
            if delay_score.empty:
                st.info("Delivery dates and review scores do not have enough matched records for this view.")
            else:
                chart = px.line(
                    delay_score, x="review_score", y="average_delay_days", markers=True,
                    labels={"review_score": "Review score", "average_delay_days": "Average days vs. estimate"},
                    title="Average delivery delay by review score",
                )
                chart.update_xaxes(dtick=1)
                st.plotly_chart(chart, use_container_width=True, key="eda_delay_score")
        st.caption("Delay is delivered date minus estimated date: positive values indicate late delivery.")

    with payment_tab:
        st.subheader("Payment mix")
        col1, col2 = st.columns(2)
        with col1:
            chart = px.bar(
                data["payment_type"].sort_values("payments"), x="payment_type", y="payments",
                labels={"payment_type": "Payment type", "payments": "Payment records"},
                title="Payment type distribution",
            )
            st.plotly_chart(chart, use_container_width=True, key="eda_payment_type")
        with col2:
            chart = px.bar(
                data["installments"], x="installments", y="payments",
                labels={"installments": "Installments", "payments": "Payment records"},
                title="Payment installment distribution",
            )
            st.plotly_chart(chart, use_container_width=True, key="eda_installments")

    with explore_tab:
        st.subheader("Inspect a source table")
        selected_name = st.selectbox("Table", list(tables))
        selected = tables[selected_name]
        schema = pd.DataFrame(
            {
                "Field": selected.columns,
                "Data type": selected.dtypes.astype(str).values,
                "Non-missing values": selected.notna().sum().values,
                "Missing values": selected.isna().sum().values,
                "Missing (%)": (selected.isna().mean() * 100).round(2).values,
                "Distinct values": selected.nunique(dropna=True).values,
            }
        )
        st.dataframe(schema, use_container_width=True, hide_index=True)
        text_columns = [column for column in selected.columns if selected[column].dtype == "object"]
        search_column = st.selectbox("Optional text filter field", ["No filter"] + text_columns) if text_columns else "No filter"
        query = st.text_input("Contains text", placeholder="Leave blank to preview the table") if text_columns else ""
        preview = selected
        if query and search_column != "No filter":
            preview = selected.loc[
                selected[search_column].astype(str).str.contains(query, case=False, na=False, regex=False)
            ]
        preview_rows = st.select_slider("Preview rows", options=[10, 25, 50, 100, 250], value=25)
        st.caption(f"Showing {min(preview_rows, len(preview)):,} of {len(preview):,} matching records.")
        st.dataframe(preview.head(preview_rows), use_container_width=True, hide_index=True)
        st.download_button(
            "Download selected table as CSV",
            data=preview.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"{selected_name.lower().replace(' ', '_')}_eda.csv",
            mime="text/csv",
        )

    st.caption(
        "Research context: explainable demand forecasts, review-derived needs, and pricing evidence "
        "are presented in the decision pages. EDA associations are descriptive and do not establish causality."
    )
