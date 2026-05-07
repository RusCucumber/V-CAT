import re
from abc import ABCMeta, abstractmethod

import pandas as pd


def _split_syntax_elements(syntax_part: str) -> list[str]:
    """ブラケット深度トラッキングにより construction 文字列を要素単位に分割する。

    ブラケット内のハイフン（例: bare-inf, to-inf）は分割対象外とする。
    """
    elements: list[str] = []
    current: list[str] = []
    depth = 0

    for ch in syntax_part:
        if ch == "[":
            depth += 1
            current.append(ch)
        elif ch == "]":
            depth -= 1
            current.append(ch)
        elif ch == "-" and depth == 0:
            elements.append("".join(current))
            current = []
        else:
            current.append(ch)

    elements.append("".join(current))
    return elements


VALID_BASE_ELEMENTS = {"v", "vcop", "obj", "comp", "obl", "compound:prt"}
VERB_TYPE_ELEMENTS = {"v", "vcop"}
VERB_ARG_ELEMENTS = {"obj", "comp", "obl"}
COMP_AUX_TAGS = {"bare-inf", "-ing", "-ed", "to-inf", "that"}


class RuleBasedDetector(metaclass=ABCMeta):
    @abstractmethod
    def detect(self, df: pd.DataFrame) -> pd.DataFrame:
        """各行を検証し '_is_rule_error' 列（bool）を追加した DataFrame を返す。"""
        ...

    def __call__(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.detect(df)


class WhitelistRuleBasedDetector(RuleBasedDetector):
    def _is_invalid(self, construction: str) -> bool:
        elements = _split_syntax_elements(construction)

        for i, element in enumerate(elements):
            if "[" in element:
                bracket_pos = element.index("[")
                base = element[:bracket_pos]
                aux_tag = element[bracket_pos + 1 : -1] if element.endswith("]") else element[bracket_pos + 1 :]
            else:
                base = element
                aux_tag = None

            if base not in VALID_BASE_ELEMENTS:
                return True

            if i == 0 and base not in VERB_TYPE_ELEMENTS:
                return True

            if aux_tag is not None and base not in {"comp", "obl", "compound:prt"}:
                return True

            if base == "comp" and aux_tag is not None and aux_tag not in COMP_AUX_TAGS:
                return True

            if base in {"obl", "compound:prt"} and aux_tag is not None:
                if aux_tag in COMP_AUX_TAGS or not re.fullmatch(r"[a-z]+", aux_tag):
                    return True

        verb_arg_count = sum(
            1
            for element in elements
            if (element.split("[")[0] if "[" in element else element) in VERB_ARG_ELEMENTS
        )
        if verb_arg_count >= 3:
            return True

        return False

    def detect(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["_is_rule_error"] = df["construction"].apply(self._is_invalid)
        return df


class WhitelistOblRuleBasedDetector(WhitelistRuleBasedDetector):
    def _is_invalid(self, construction: str) -> bool:
        if "obl" in construction:
            return True
        return super()._is_invalid(construction)
