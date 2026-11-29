/**
 * Plotly partial bundle: only the trace types the platform uses.
 * Keeps the bundle at ~1 MB instead of the ~3.5 MB full build.
 */
import PlotlyCore from "plotly.js/lib/core";
import scatterModule from "plotly.js/lib/scatter";
import barModule from "plotly.js/lib/bar";
import boxModule from "plotly.js/lib/box";

PlotlyCore.register([scatterModule, barModule, boxModule] as never);

export default PlotlyCore;
