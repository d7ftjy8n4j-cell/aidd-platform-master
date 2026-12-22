"""跨页面交接待分析分子。训练数据和模型不随待分析列表一起清空。"""

from collections.abc import Iterable, MutableMapping
from typing import Any

IMPORTED_MODE = "📦 已导入数据"


def clear_pipeline_results(state: MutableMapping[str, Any]) -> None:
    for key in ("pipeline_results", "pipeline_smiles_list", "pipeline_detail_selector"):
        state.pop(key, None)


def replace_batch(state: MutableMapping[str, Any], smiles: Iterable[str], source: str) -> None:
    """显式发送时，即使两批等长或内容相同，也要丢弃上一批的编辑和输出。"""
    state["batch_smiles_list"] = list(smiles)
    state["batch_data_source"] = source
    clear_pipeline_results(state)
    state.pop("pipeline_edited_smiles", None)
    state["pipeline_input_mode"] = IMPORTED_MODE

    # 从聚类页发送子集时保留产生它的聚类结果，便于返回查看。
    if source == "clustering":
        state["cluster_subset_sent"] = True
    else:
        for key in (
            "cluster_summary", "cluster_molecules", "cluster_mol_ids",
            "cluster_score_scores", "cluster_subset_sent",
        ):
            state.pop(key, None)
