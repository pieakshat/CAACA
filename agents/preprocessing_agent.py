import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


class PreprocessingAgent:
    def __init__(self):
        self.preprocessor = None

    def preprocess_dataframe(self, df: pd.DataFrame, target_column: str = None) -> pd.DataFrame:
        print("Performing basic data preprocessing...")
        df_processed = df.copy()

        # Drop ID-like columns (Unnamed index, cols named 'id', or all-unique integer cols)
        id_cols = []
        for col in df_processed.columns:
            if col == target_column:
                continue
            all_unique = df_processed[col].nunique() == len(df_processed)
            name_is_id = col.strip().lower().replace(' ', '').replace('_', '') in ('id', 'unnamed0', 'index')
            is_int = pd.api.types.is_integer_dtype(df_processed[col])
            if all_unique and (name_is_id or is_int):
                id_cols.append(col)
        if id_cols:
            print(f"Dropping ID-like columns: {id_cols}")
            df_processed = df_processed.drop(columns=id_cols)

        features_df = df_processed.drop(columns=[target_column]) if target_column and target_column in df_processed.columns else df_processed
        numerical_features = features_df.select_dtypes(include=['number']).columns.tolist()
        categorical_features = features_df.select_dtypes(include=['object', 'category']).columns.tolist()

        print(f"Numerical features: {numerical_features}")
        print(f"Categorical features: {categorical_features}")

        numerical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='mean')),
            ('scaler', StandardScaler())
        ])
        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ])

        transformers_list = []
        if numerical_features:
            transformers_list.append(('num', numerical_transformer, numerical_features))
        if categorical_features:
            transformers_list.append(('cat', categorical_transformer, categorical_features))

        if not transformers_list:
            print("No features to preprocess.")
            return df_processed

        self.preprocessor = ColumnTransformer(transformers=transformers_list, remainder='passthrough')

        if target_column and target_column in df_processed.columns:
            y = df_processed[target_column]
            X = df_processed.drop(columns=[target_column])
        else:
            X = df_processed
            y = None

        X_processed_array = self.preprocessor.fit_transform(X)
        processed_feature_names = self.preprocessor.get_feature_names_out()
        df_processed = pd.DataFrame(X_processed_array, columns=processed_feature_names, index=X.index)

        if y is not None:
            df_processed[target_column] = y

        print("Preprocessing complete.")
        return df_processed
