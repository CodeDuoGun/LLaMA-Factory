import re
import unicodedata
from decimal import Decimal, InvalidOperation

import cn2an


def normalize_drug_num(drug_num: str | int | float | None) -> str:
    """标准化药物剂量，返回字符串。

    支持阿拉伯数字、中文数字及“各”字前缀。
    无法识别的剂量保留原始内容，不进行推测。
    """
    if drug_num is None:
        return ""

    original_value = str(drug_num)

    # 字符标准化，处理全角字符及空白字符
    value = unicodedata.normalize("NFKC", original_value)
    value = re.sub(r"\s+", "", value)

    if not value:
        return ""

    # 处理各+数字的情况
    value = re.sub(r"^各", "", value)

    # 处理中文半数
    if value in ("半", "一半"):
        return "0.5"

    try:
        # 处理阿拉伯数字
        if re.fullmatch(r"(?:\d+(?:\.\d+)?|\.\d+)", value):
            num = Decimal(value)

        # 处理中文数字及中阿混合数字
        elif re.fullmatch(
            r"[零〇一二两三四五六七八九十百千万亿"
            r"壹贰叁肆伍陆柒捌玖拾佰仟点\d.]+",
            value,
        ):
            num = Decimal(str(cn2an.cn2an(value, "smart")))

        else:
            return original_value

        # 非法剂量保留原始内容
        if not num.is_finite() or num < 0:
            return original_value

        # 转换为字符串，去除小数末尾多余的 0
        result = format(num, "f")

        if "." in result:
            result = result.rstrip("0").rstrip(".")

        return result

    except (ValueError, TypeError, InvalidOperation, OverflowError):
        return original_value