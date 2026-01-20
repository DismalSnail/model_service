
import os

import numpy as np
import pandas as pd

from src.model_factory.utils.text_util import (get_texts,pad_sequences)


from src.model_factory.preprocessing.base_preprocessor import (BasePreprocessor,check_is_fitted)
from src.model_factory.loader.data_split import Vocab
from src.model_factory.utils.wdtypes import (
    List,
    Optional
)


class TextPreprocessor(BasePreprocessor):

    def __init__(
        self,
        text_col: str,
        max_vocab: int = 30000,
        min_freq: int = 5,
        maxlen: int = 80,
        pad_first: bool = True,
        pad_idx: int = 1,
        already_processed: Optional[bool] = False,
        word_vectors_path: Optional[str] = None,
        n_cpus: Optional[int] = None,
        verbose: int = 1,
    ):
        super(TextPreprocessor, self).__init__()

        self.text_col = text_col
        self.max_vocab = max_vocab
        self.min_freq = min_freq
        self.maxlen = maxlen
        self.pad_first = pad_first
        self.pad_idx = pad_idx
        self.already_processed = already_processed
        self.word_vectors_path = word_vectors_path
        self.verbose = verbose
        self.n_cpus = n_cpus if n_cpus is not None else os.cpu_count()

        self.is_fitted = False

    def fit(self, df: pd.DataFrame) -> BasePreprocessor:
        texts = self._read_texts(df)
        tokens = get_texts(texts, self.n_cpus)

        self.vocab:Vocab = Vocab(
            max_vocab=self.max_vocab,
            min_freq=self.min_freq,
            pad_idx=self.pad_idx,
        ).fit(
            tokens,
        )

        if self.verbose:
            print("The vocabulary contains {} tokens".format(len(self.vocab.stoi)))

        self.is_fitted = True

        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        check_is_fitted(self, attributes=["vocab"])
        texts = self._read_texts(df)
        tokens = get_texts(texts, self.n_cpus)
        return self._pad_sequences(tokens)

    def transform_direct(self, df: pd.DataFrame) -> np.ndarray:
        texts = self._read_texts(df)
        tokens = get_texts(texts, self.n_cpus)
        return self._pad_sequences(tokens)

    def transform_sample(self, text: str) -> np.ndarray:
        check_is_fitted(self, attributes=["vocab"])
        tokens = get_texts([text], self.n_cpus)
        return self._pad_sequences(tokens)[0]

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        """Combines `fit` and `transform`

        Parameters
        ----------
        df: pd.DataFrame
            Input pandas dataframe

        Returns
        -------
        np.ndarray
            Padded, _'numericalised'_ sequences
        """
        return self.fit(df).transform(df)

    def _pad_sequences(self, tokens: List[List[str]]) -> np.ndarray:
        sequences = [self.vocab.transform(t) for t in tokens]
        padded_seq = np.array(
            [
                pad_sequences(
                    s,
                    maxlen=self.maxlen,
                    pad_first=self.pad_first,
                    pad_idx=self.pad_idx,
                )
                for s in sequences
            ]
        )
        return padded_seq

    def _read_texts(
        self, df: pd.DataFrame, root_dir: Optional[str] = None
    ) -> List[str]:
        if root_dir is not None:
            if not os.path.exists(root_dir):
                raise ValueError(
                    "root_dir does not exist. Please create it before fitting the preprocessor"
                )
            texts_fnames = df[self.text_col].tolist()
            texts: List[str] = []
            for texts_fname in texts_fnames:
                with open(os.path.join(root_dir, texts_fname), "r") as f:
                    texts.append(f.read().replace("\n", ""))
        else:
            texts = df[self.text_col].tolist()

        return texts

    def _load_vocab(self, vocab: Vocab) -> None:
        self.vocab = vocab

    def __repr__(self) -> str:
        list_of_params: List[str] = ["text_col={text_col}"]
        list_of_params.append("max_vocab={max_vocab}")
        list_of_params.append("min_freq={min_freq}")
        list_of_params.append("maxlen={maxlen}")
        list_of_params.append("pad_first={pad_first}")
        list_of_params.append("pad_idx={pad_idx}")
        list_of_params.append("already_processed={already_processed}")
        if self.word_vectors_path is not None:
            list_of_params.append("word_vectors_path={word_vectors_path}")
        if self.n_cpus is not None:
            list_of_params.append("n_cpus={n_cpus}")
        if self.verbose is not None:
            list_of_params.append("verbose={verbose}")
        all_params = ", ".join(list_of_params)
        return f"TextPreprocessor({all_params.format(**self.__dict__)})"

