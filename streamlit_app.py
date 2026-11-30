import altair as alt
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Mushroom model comparison", layout="wide")

# one colour per model, used in every chart
COLORS = {"Decision tree": "#2A9D8F", "KNN": "#F4A261", "Logistic regression": "#8E6BBF"}
GREEN, AMBER, RED = "#2F7D5B", "#E9C46A", "#B93A32"
MODEL_SCALE = alt.Scale(domain=list(COLORS), range=list(COLORS.values()))

# results copied from the team comparison table
# decision tree and KNN: 12,181 test mushrooms; logistic regression: 12,214 (split before duplicates were dropped)
# replace this block with pd.read_csv(...) once the results csv files are merged
results = pd.DataFrame({
    "Model": ["Decision tree", "KNN", "Logistic regression"],
    "Test accuracy (%)": [98.01, 99.22, 70.48],
    "Test mistakes": [242, 95, 3606],
    "Poisonous called edible": [135, 46, 2031],
    "Poisonous recall (%)": [98.0, 99.32, 70.04],
    "Macro F1": [0.98, 0.9921, 0.70],
    "CV balanced acc": [0.9792, 0.9906, 0.6944],
    "CV recall (poisonous)": [0.9828, 0.9930, 0.6900],
    "CV precision (edible)": [0.9786, 0.9913, 0.6450],
    "Train - CV gap": [0.0204, 0.0091, 0.0009],
    "Grid search time (s)": [57.73, 2038.24, 18.32],
}).set_index("Model")

best_params = {"Decision tree": "max_depth None, min_samples_leaf 1, class_weight balanced",
               "KNN": "n_neighbors 5, weights uniform",
               "Logistic regression": "C 1, class_weight balanced"}

# [[edible->edible, edible->poisonous], [poisonous->edible, poisonous->poisonous]]
# tree from the notebook plot; KNN and logistic regression worked out from their mistake counts
matrices = {"Decision tree": [[5329, 107], [135, 6610]],
            "KNN": [[5387, 49], [46, 6699]],
            "Logistic regression": [[3861, 1575], [2031, 4747]]}

# top 15 feature importances of the tuned tree (from the notebook output)
importances = pd.DataFrame({
    "Feature": ["stem-width", "stem-height", "cap-diameter", "gill-color_y", "does-bruise-or-bleed_f",
                "gill-color_w", "has-ring_t", "cap-color_n", "cap-shape_x", "cap-color_w",
                "cap-color_r", "cap-color_e", "gill-color_g", "cap-shape_o", "habitat_d"],
    "Importance": [0.194, 0.103, 0.102, 0.053, 0.037, 0.035, 0.035, 0.030, 0.028, 0.026,
                   0.023, 0.022, 0.022, 0.020, 0.020],
})
importances["Type"] = ["Numeric"] * 3 + ["Categorical"] * 12


def model_bar(col, title, fmt="{:,.0f}", height=300):
    d = results[[col]].dropna().reset_index()
    d.columns = ["Model", "value"]
    base = alt.Chart(d).encode(
        x=alt.X("Model:N", sort=None, title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("value:Q", title=None),
        color=alt.Color("Model:N", scale=MODEL_SCALE, legend=None),
        tooltip=["Model", alt.Tooltip("value:Q", format=",.2f")])
    bars = base.mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
    labels = base.mark_text(dy=-9, fontSize=14, fontWeight="bold").encode(text=alt.Text("value:Q", format=",.2f" if "." in fmt else ",.0f"))
    st.altair_chart((bars + labels).properties(title=title, height=height), width="stretch")


def confusion(name):
    m = matrices[name]
    d = pd.DataFrame({
        "True": ["Edible", "Edible", "Poisonous", "Poisonous"],
        "Predicted": ["Edible", "Poisonous", "Edible", "Poisonous"],
        "Count": [m[0][0], m[0][1], m[1][0], m[1][1]],
        "Kind": ["Correct", "Edible flagged poisonous (harmless)", "Poisonous called edible (dangerous)", "Correct"]})
    base = alt.Chart(d).encode(x=alt.X("Predicted:N", sort=["Edible", "Poisonous"], axis=alt.Axis(labelAngle=0)),
                               y=alt.Y("True:N", sort=["Edible", "Poisonous"]))
    rect = base.mark_rect().encode(color=alt.Color("Kind:N", legend=alt.Legend(orient="bottom", title=None, labelLimit=300),
        scale=alt.Scale(domain=["Correct", "Edible flagged poisonous (harmless)", "Poisonous called edible (dangerous)"],
                        range=[GREEN, AMBER, RED])), tooltip=["True", "Predicted", "Count"])
    text = base.mark_text(fontSize=20, fontWeight="bold", color="white").encode(text=alt.Text("Count:Q", format=",.0f"))
    st.altair_chart((rect + text).properties(title=name, height=260), width="stretch")


st.title("Edible or poisonous? Model comparison")
st.caption("Simulated data, 10 features. For a class project, never use it to decide what is safe to eat.")

tabs = st.tabs(["Overview", "Safety", "Confusion matrices", "Validation", "Run time", "Tree features", "Data and method", "Limitations"])

with tabs[0]:
    st.info("Main question: how many poisonous mushrooms does each model call edible? KNN is the safest, "
            "the decision tree is the fastest to train, and logistic regression is not usable.")
    cols = st.columns(3)
    for col, (name, row) in zip(cols, results.iterrows()):
        col.metric(name, f"{row['Test accuracy (%)']:.2f}% accuracy",
                   f"{int(row['Poisonous called edible']):,} poisonous called edible", delta_color="inverse")
    st.subheader("All results")
    st.dataframe(results, width="stretch")
    st.subheader("Best settings from the grid search")
    st.table(pd.Series(best_params, name="Best parameters"))
    with st.expander("How to read the metrics"):
        st.markdown("""
- **Poisonous called edible:** poisonous mushrooms the model wrongly predicts as edible. The dangerous mistake.
- **Poisonous recall:** the share of poisonous mushrooms the model catches.
- **CV precision (edible):** when the model says edible, how often it is right.
- **Balanced accuracy / macro F1:** overall scores that treat both classes equally.
- **Train - CV gap:** training accuracy minus validation accuracy. A big gap means overfitting.
""")

with tabs[1]:
    st.caption("Test set: 12,181 mushrooms (6,745 poisonous) for the tree and KNN; 12,214 (6,778 poisonous) for logistic regression.")
    a, b = st.columns(2)
    with a:
        model_bar("Poisonous called edible", "Poisonous mushrooms called edible (lower is better)")
    with b:
        model_bar("Poisonous recall (%)", "Poisonous recall, % (higher is better)")
    model_bar("Test accuracy (%)", "Test accuracy, %")
    st.warning("Even the best model misses about 0.7% of poisonous mushrooms. That is too many for real use.")

with tabs[2]:
    st.caption("Rows are the true class, columns the predicted class. Red is the dangerous cell.")
    for col, name in zip(st.columns(3), matrices):
        with col:
            confusion(name)
    st.caption("All Model matrices are worked out from their mistake counts.")

with tabs[3]:
    model_bar("Train - CV gap", "Train - CV gap (overfitting check)", fmt="{:.4f}")
    st.caption("The tree and KNN fit the training data almost perfectly, so they overfit a little. "
               "Logistic regression has a tiny gap because it underfits: it scores low on training data too.")

with tabs[4]:
    model_bar("Grid search time (s)", "Total grid search time, seconds")
    st.write("KNN took about 35 times longer than the tree. The times depend on grid size, n_jobs and each "
             "laptop, so only a rough comparison is valid.")

with tabs[5]:
    imp = alt.Chart(importances).mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4).encode(
        y=alt.Y("Feature:N", sort="-x", title=None), x=alt.X("Importance:Q", title="Importance"),
        color=alt.Color("Type:N", scale=alt.Scale(domain=["Numeric", "Categorical"], range=["#2A9D8F", "#F4A261"]), legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["Feature", "Type", alt.Tooltip("Importance:Q", format=".3f")]).properties(title="Top 15 feature importances (decision tree)", height=420)
    st.altair_chart(imp, width="stretch")
    st.write("Stem-width is clearly first, then stem-height and cap-diameter. Together these three carry about 40% of the "
             "importance, and the 15 bars shown about 75%. Importance shows what the tree used, not what makes a mushroom poisonous.")

with tabs[6]:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", "60,903", "after dropping 166 duplicates", delta_color="off")
    c2.metric("Species behind the data", "173")
    c3.metric("Train / test", "48,722 / 12,181")
    c4.metric("Features", "10", "3 numeric, 7 categorical", delta_color="off")
    st.markdown("""
- **Data:** UCI Secondary Mushroom dataset, simulated from 173 real species.
- **Classes:** training set 44.6% edible and 55.4% poisonous; test set 5,436 edible and 6,745 poisonous.
- **Features:** cap-diameter, stem-height, stem-width, cap-color, cap-shape, does-bruise-or-bleed, gill-color, has-ring, season, habitat.
- **Same setup for every model:** 80/20 stratified split, random seed 0, 5-fold stratified cross-validation, same scorers. Logistic regression was scored on an older split of 12,214 test mushrooms.
- **Tuning:** grid search with balanced accuracy as the selection metric; the test set was used only once at the end.
""")

with tabs[7]:
    st.subheader("Data")
    st.info("""
- The data is simulated from only 173 species, so it is not varied enough. Many rows are near-copies of each other, and a random split puts look-alikes in both train and test.
- Because of that the scores are probably optimistic, and a model could do worse on species it has never seen.
- There are no real photos and no regional, age or weather differences.
""")
    st.subheader("Features")
    st.info("""
- We kept only 10 of the 20 original features. Some were dropped because they were mostly missing (for example veil-type and spore-print-color), but the choice still limits what the models can separate.
- With fewer features, some mushrooms fit several species with different edibility, and the models cannot tell them apart.
- An app could only collect some of these features reliably from photos, for example measuring stem width by eye is hard.
""")
    st.subheader("The best model (KNN)")
    st.error("""
- It scores the best (99.22% accuracy, 46 poisonous called edible), but that does not make it safe: about 0.7% of poisonous mushrooms are still predicted as edible.
- KNN works by finding the closest training rows, which suits simulated data full of look-alikes. Its high score may drop more than the others on new species.
- It cannot explain its answers, while the decision tree at least shows which features it used.
- It is slow: every prediction is compared with all the training rows, and its grid search took about 2,038 seconds.
""")
    st.subheader("Technical")
    st.warning("""
- The KNN grid search was hard to run. With n_jobs=-1 every worker copied the data and the computer ran out of memory. With fewer workers it finished, but it took much longer.
- Because of this we kept the grid small (only a few values of k and the weighting) and switched off the training scores, so we may not have found the best k.
- Run times depend on the grid size, n_jobs and each laptop, so the comparison between models is only rough.
""")
    st.subheader("Next steps")
    st.success("""
- Evaluate on held-out species, set a go/no-go target for poisonous called edible, and collect more varied data.
- Test more features and a wider KNN grid on a machine with more memory.
""")
