from abc import abstractmethod


class CommonSplit:

    @abstractmethod
    def preprocess(self, text:str):
        """
        数据预处理操作
        :return:
        """
        pass

    @abstractmethod
    def split(self, text:str):
        """
        对文本进行分词操作
        :return:
        """
        pass