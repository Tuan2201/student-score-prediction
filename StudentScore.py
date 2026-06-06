import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

from sklearn.metrics import mean_squared_error, mean_absolute_error, root_mean_squared_error, r2_score
from ydata_profiling import ProfileReport
from lazypredict.Supervised import LazyRegressor

data = pd.read_csv("StudentScore.xls")
profile = ProfileReport(data, title="Score Report")
profile.to_file("score.html")
target = "math score"
x = data.drop(target, axis=1)
y = data[target]
# print(data[["reading score", "writing score", "math score"]].corr())

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=1009)

num_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

nom_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(sparse_output=False))
])

education_values = [
    "some high school",
    "high school",
    "some college",
    "associate's degree",
    "bachelor's degree",
    "master's degree"
]
gender_values = x_train["gender"].unique()
lunch_values = x_train["lunch"].unique()
test_prep_values = x_train["test preparation course"].unique()
ord_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OrdinalEncoder(categories=[
        education_values,
        gender_values,
        lunch_values,
        test_prep_values
    ]))
])

preprocessor = ColumnTransformer(transformers=[
    ("num_features", num_transformer, ["reading score", "writing score"]),
    ("nom_features", nom_transformer, ["race/ethnicity"]),
    ("ord_features", ord_transformer, ["parental level of education", "gender", "lunch", "test preparation course"])
])

model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(random_state=100))
])

params = {
    "regressor__n_estimators": [50, 100, 200],
    "regressor__criterion": ["squared_error", "absolute_error", "friedman_mse", "poisson"],
    "regressor__max_depth": [None, 2, 5, 10],
    "preprocessor__num_features__imputer__strategy": ["mean", "median"]
}

# gs_model = GridSearchCV(
#     estimator=model,
#     param_grid=params,
#     scoring="r2",
#     cv=5,
#     verbose=2,
#     n_jobs=4
# )
gs_model = RandomizedSearchCV(
    estimator=model,
    param_distributions=params,
    n_iter=20,
    scoring="r2",
    cv=5,
    verbose=2,
    n_jobs=4
)

gs_model.fit(x_train, y_train)
print(gs_model.best_score_)
print(gs_model.best_params_)
y_predict = gs_model.predict(x_test)
print("MAE: {}".format(mean_absolute_error(y_test, y_predict)))
print("MSE: {}".format(mean_squared_error(y_test, y_predict)))
print("RMSE: {}".format(root_mean_squared_error(y_test, y_predict)))
print("R2: {}".format(r2_score(y_test, y_predict)))
# reg = LazyRegressor(verbose=0, ignore_warnings=True, custom_metric=None)
# models, predictions = reg.fit(x_train, x_test, y_train, y_test)
# MAE: 4.206010204354248
# MSE: 28.207824910823916
# RMSE: 5.311103925816545
# R2: 0.8601293374767667