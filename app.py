from shiny.express import ui, render, input
from constants import stocks, indexes
from shiny import reactive
import yfinance as yf

from plots import (
    plot_advanced_volatility_cone,
    plot_returns_regression,
    plot_volatility_with_zscore,
)


@ui.bind_task_button(button_id="process")
@reactive.extended_task
async def compute(stock, index):
    data = yf.download(tickers=[stock, index], period="5y")
    return (
        plot_volatility_with_zscore(data, stock),
        plot_advanced_volatility_cone(data, stock),
        plot_returns_regression(data, stock, index),
    )


with ui.sidebar(bg="#f8f8f8", open="always", title="VolBench"):
    ui.markdown(
        """
        VolBench, finansal enstrümanların volatilite analizini yapmak için geliştirilmiş bir araçtır.
        """
    )
    ui.input_select(
        "stock",
        "Hisse Senedi Seçiniz:",
        choices=stocks,
    )
    ui.input_select(
        "index",
        "Endeks Seçiniz:",
        choices=indexes,
    )
    ui.input_action_button("process", "Hesaplamaları Başlat")

    @reactive.effect
    @reactive.event(input.process, ignore_none=True)
    def handle_button_click():
        compute(input.stock(), input.index())


with ui.navset_tab():
    with ui.nav_panel("Volatilite"):

        @render.plot
        def display_plot1():
            return compute.result()[0]

    with ui.nav_panel("Volatilite Konisi"):

        @render.plot
        def display_plot2():
            return compute.result()[1]

    with ui.nav_panel("Regresyon Analizi"):

        @render.plot
        def display_plot3():
            return compute.result()[2]
