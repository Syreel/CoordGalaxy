import pandas as pd

from .information_operation_preprocessing import InformationOperationPreprocessing


class China2Preprocessing(InformationOperationPreprocessing):
    """Preprocess the China2 Information Operations dataset into the framework schema."""

    def normalize_data(self, df: pd.DataFrame, filename: str) -> pd.DataFrame:
        """
        Normalize China2 post data and save it under temp_data.

        China2 ships in the shared Information Operations schema already used by Venezuela1
        and Ecuador: post/account ids, reply and repost account ids, URL/hashtag/mention
        list columns, and the is_control label. No dataset-specific remapping is needed.

        Two properties of this dataset matter when reading its communities. The control side
        is the largest available here -- 1,705,976 posts from 35,806 accounts, an even split
        with the coordinated side -- while the coordinated side rests on only 191 accounts,
        so roughly 8,900 posts per account. That concentration is the same signature that in
        Russia2 put 96.5% of coordinated posts inside a single community, so the share of
        POSTS in the largest community, not the share of accounts, is the number to check.

        Second, despite the attribution the coordinated posts are 59.7% Arabic and only 5.5%
        Chinese, against a largely English control side. Community structure therefore has to
        be checked against language before any between-community difference is read as a
        difference in behaviour.

        :param df: Raw China2 post dataframe.
        :param filename: Name of the normalized CSV file to save under temp_data.
        :return: Normalized China2 dataframe.
        """
        return super().normalize_data(df, filename)
