"""根据显式依赖和资源冲突安排同一批工具的执行顺序。"""

from collections.abc import Iterable, Mapping, Sequence
from graphlib import TopologicalSorter

from .resources import Access


def plan(
    accesses: Sequence[Access], requires: Mapping[int, Iterable[int]] | None
) -> tuple[TopologicalSorter, list[set[int]]]:
    graph = TopologicalSorter()
    # 资源冲突只要求前序调用结束，只有显式依赖要求前序调用成功。
    required: list[set[int]] = [set() for _ in accesses]
    for index, parents in (requires or {}).items():
        deps = set(parents)
        if any(type(i) is not int or not 0 <= i < len(accesses) for i in (index, *deps)):
            raise ValueError("Unknown tool dependency index")
        required[index] = deps

    barrier = None
    group: list[int] = []
    writers: list[int] = []
    for i, access in enumerate(accesses):
        graph.add(i, *required[i])
        if barrier is not None:
            graph.add(i, barrier)
        # 无法限定路径的写操作必须等待整组完成，后续调用也必须等它结束。
        if not access.shared and access.path is None:
            graph.add(i, *group)
            barrier = i
            group.clear()
            writers.clear()
            continue
        for j in writers if access.shared else group:
            if access.conflicts(accesses[j]):
                graph.add(i, j)
        group.append(i)
        if not access.shared:
            writers.append(i)
    graph.prepare()
    return graph, required
