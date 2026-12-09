import pandas as pd

from .information_operation_preprocessing import InformationOperationPreprocessing


class Iran1Preprocessing(InformationOperationPreprocessing):
    """Preprocess the Iran1 Information Operations dataset into the framework schema."""

    def normalize_data(self, df: pd.DataFrame, filename: str) -> pd.DataFrame:
        """
        Normalize Iran1 post data and save it under temp_data.

        Iran1 ships in the shared Information Operations schema already used by Venezuela1
        and Ecuador: post/account ids, reply and repost account ids, URL/hashtag/mention
        list columns, and the is_control label. No dataset-specific remapping is needed.

        Note on this dataset's shape: 660 coordinated accounts, 592 of them writing in en, es,
        ar or fr. French is the largest language among coordinated posts (29.0%) but has
        almost no control counterpart -- 323,801 coordinated posts against 5,188 control --
        and Arabic is similarly unbalanced (154,326 against 9,766). English and Spanish carry
        most of the control side.

        :param df: Raw Iran1 post dataframe.
        :param filename: Name of the normalized CSV file to save under temp_data.
        :return: Normalized Iran1 dataframe.
        """
        return super().normalize_data(df, filename)
