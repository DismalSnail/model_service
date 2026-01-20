
import jieba,re,os

from src.model_factory.loader.split.common_split import CommonSplit

# 过滤HTML标签
html_regx = r'<[^>]+>'

# 标点符号处理
dot_regx = r'[^\u4e00-\u9fff\s]'

# 过滤规则集合
filter_regx = [html_regx, dot_regx]

current_file_path = os.path.abspath(__file__)


class ChineseSplit(CommonSplit):
    """
    对中文进行分词，统计词频并对数据进行预处理，剔除影响句子表达的文字。
    """

    # 设置静态共享变量
    stop_words = []

    def __init__(self):
        # 判断是否需要重复加载
        self.load_stopwords()

    def preprocess(self,text:str):
        """
        数据预处理操作，实现中文文本数据的预处理
        :return:
        """
        for regx in filter_regx:
            text = re.sub(regx,'',text).strip()

    def split(self, text:str)->list:
        """
        对文本进行分词操作
        :return:
        """
        #数据预处理
        self.preprocess(text)
        # 采用jieba分词
        words = jieba.lcut(text)
        # 去除停用词
        return [word for word in words if word not in self.get_stopwords()]

    @staticmethod
    def load_stopwords():
        """
        加载停用词
        :return:
        """
        # 获取当前路径
        stop_word_path = os.path.join(os.path.abspath(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))),"data","stopwords.txt")
        if not ChineseSplit.stop_words:
            with open(stop_word_path, 'r', encoding='utf-8') as f:
                ChineseSplit.stop_words = set(line.strip() for line in f)

    @classmethod
    def get_stopwords(cls):
        return cls.stop_words


if __name__ == '__main__':
    current_path = os.path.abspath(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
    print(os.path.join(current_path,"data","stopwords.txt"))