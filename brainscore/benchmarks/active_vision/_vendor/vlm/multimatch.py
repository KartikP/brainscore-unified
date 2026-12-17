# ruff: noqa: F401, F601, F841
# From multimatch_gaze (https://github.com/adswa/multimatch_gaze, MIT, Copyright (c) 2018 Adina Wagner).
# Licence texts: _vendor/THIRD_PARTY_LICENSES.md.
# Copied unchanged from the analysis code of the paper (README.md)
# Local edits (if any) are marked with "# avbench:" comments. Do not edit otherwise;
# re-vendor instead, so the port stays diffable against the source.
"""MultiMatch scanpath comparison.

Vendored, near-verbatim copy of
https://github.com/AdinaWagner/multimatch/blob/master/multimatch/multimatch.py
(used by https://github.com/cvlab-stonybrook/Scanpath_Prediction).

Modifications relative to upstream:
- Replace deprecated ``np.asscalar(x)`` (removed in NumPy >= 1.23) with ``int(x)``.
- Drop the unused ``__main__`` CLI section.
"""

from __future__ import annotations

import collections
import math

import numpy as np


def cart2pol(x, y):
    rho = np.sqrt(x ** 2 + y ** 2)
    theta = np.arctan2(y, x)
    return rho, theta


def calcangle(x1, x2):
    angle = math.degrees(
        math.acos(
            np.dot(x1, x2) / (np.linalg.norm(x1) * np.linalg.norm(x2))
        )
    )
    return angle


def gen_scanpath_structure(data):
    fixation_x, fixation_y, fixation_dur = [], [], []
    saccade_x, saccade_y = [], []
    saccade_lenx, saccade_leny = [], []
    saccade_theta, saccade_rho = [], []
    length = np.shape(data)[0]
    for i in range(0, length):
        fixation_x.append(data[i][0])
        fixation_y.append(data[i][1])
        fixation_dur.append(data[i][2])
    for i in range(0, length - 1):
        saccade_x.append(data[i][0])
        saccade_y.append(data[i][1])
    for i in range(1, length):
        saccade_lenx.append(fixation_x[i] - saccade_x[i - 1])
        saccade_leny.append(fixation_y[i] - saccade_y[i - 1])
        rho, theta = cart2pol(saccade_lenx[i - 1], saccade_leny[i - 1])
        saccade_rho.append(rho)
        saccade_theta.append(theta)
    eyedata = collections.OrderedDict()
    eyedata['fixation_x'] = fixation_x
    eyedata['fixation_y'] = fixation_y
    eyedata['fixation_dur'] = fixation_dur
    eyedata['saccade_x'] = saccade_x
    eyedata['saccade_y'] = saccade_y
    eyedata['saccade_lenx'] = saccade_lenx
    eyedata['saccade_leny'] = saccade_leny
    eyedata['saccade_theta'] = saccade_theta
    eyedata['saccade_rho'] = saccade_rho
    return eyedata


def cal_vectordifferences(data1, data2):
    x1 = np.asarray(data1['saccade_lenx'])
    x2 = np.asarray(data2['saccade_lenx'])
    y1 = np.asarray(data1['saccade_leny'])
    y2 = np.asarray(data2['saccade_leny'])
    M = []
    row = []
    for i in range(0, len(x1)):
        x_diff = abs(x1[i] * np.ones(len(x2)) - x2)
        y_diff = abs(y1[i] * np.ones(len(y2)) - y2)
        row.append(np.asarray(np.sqrt(x_diff ** 2 + y_diff ** 2)))
        M = np.stack(row)
    return M


def createdirectedgraph(szM, M, M_assignment):
    adjacent = {}
    weight = {}
    for i in range(0, szM[0]):
        for j in range(0, szM[1]):
            currentNode = i * szM[1] + j
            if (i == szM[0] - 1) & (j < szM[1] - 1):
                adjacent[M_assignment[i, j]] = [currentNode + 1]
                weight[M_assignment[i, j]] = [M[i, j + 1]]
            elif (i < szM[0] - 1) & (j == szM[1] - 1):
                adjacent[M_assignment[i, j]] = [currentNode + szM[1]]
                weight[M_assignment[i, j]] = [M[i + 1, j]]
            elif (i == szM[0] - 1) & (j == szM[1] - 1):
                adjacent[M_assignment[i, j]] = [currentNode]
                weight[M_assignment[i, j]] = [0]
            else:
                adjacent[M_assignment[i, j]] = [
                    currentNode + 1,
                    currentNode + szM[1],
                    currentNode + szM[1] + 1,
                ]
                weight[M_assignment[i, j]] = [
                    M[i, j + 1],
                    M[i + 1, j],
                    M[i + 1, j + 1],
                ]
    Startnodes = range(0, szM[0] * szM[1])
    weightedEdges = []
    for i in range(0, len(adjacent)):
        weightedEdges.append(
            list(zip(list(adjacent.values())[i], list(weight.values())[i]))
        )
    weightedGraph = {}
    for i in range(0, len(weightedEdges)):
        weightedGraph[Startnodes[i]] = dict(weightedEdges[i])
    return weightedGraph


def dijkstra(weightedGraph, start, end):
    dist = {}
    pred = {}
    to_assess = weightedGraph.keys()
    for node in weightedGraph:
        dist[node] = float('inf')
        pred[node] = None
    sp_set = []
    dist[start] = 0
    while len(sp_set) < len(to_assess):
        still_in = {
            node: dist[node]
            for node in [node for node in to_assess if node not in sp_set]
        }
        closest = min(still_in, key=dist.get)
        sp_set.append(closest)
        for node in weightedGraph[closest]:
            if dist[node] > dist[closest] + weightedGraph[closest][node]:
                dist[node] = dist[closest] + weightedGraph[closest][node]
                pred[node] = closest
    path = [end]
    while start not in path:
        path.append(pred[path[-1]])
    return path[::-1], dist[end]


def cal_angulardifference(data1, data2, path, M_assignment):
    theta1 = data1['saccade_theta']
    theta2 = data2['saccade_theta']
    anglediff = []
    for k in range(0, len(path)):
        i, j = np.where(M_assignment == path[k])
        spT = [theta1[int(i)], theta2[int(j)]]
        for t in range(0, len(spT)):
            if spT[t] < 0:
                spT[t] = math.pi + (math.pi + spT[t])
        spT = abs(spT[0] - spT[1])
        if spT > math.pi:
            spT = 2 * math.pi - spT
        anglediff.append(spT)
    return anglediff


def cal_durationdifference(data1, data2, path, M_assignment):
    dur1 = data1['fixation_dur']
    dur2 = data2['fixation_dur']
    durdiff = []
    for k in range(0, len(path)):
        i, j = np.where(M_assignment == path[k])
        maxlist = [dur1[int(i)], dur2[int(j)]]
        durdiff.append(
            abs(dur1[int(i)] - dur2[int(j)]) / abs(max(maxlist))
        )
    return durdiff


def cal_lengthdifference(data1, data2, path, M_assignment):
    len1 = np.asarray(data1['saccade_rho'])
    len2 = np.asarray(data2['saccade_rho'])
    lendiff = []
    for k in range(0, len(path)):
        i, j = np.where(M_assignment == path[k])
        lendiff.append(abs(len1[i] - len2[j]))
    return lendiff


def cal_positiondifference(data1, data2, path, M_assignment):
    x1 = np.asarray(data1['saccade_x'])
    x2 = np.asarray(data2['saccade_x'])
    y1 = np.asarray(data1['saccade_y'])
    y2 = np.asarray(data2['saccade_y'])
    posdiff = []
    for k in range(0, len(path)):
        i, j = np.where(M_assignment == path[k])
        posdiff.append(
            math.sqrt(
                (x1[int(i)] - x2[int(j)]) ** 2
                + (y1[int(i)] - y2[int(j)]) ** 2
            )
        )
    return posdiff


def cal_vectordifferencealongpath(data1, data2, path, M_assignment):
    x1 = np.asarray(data1['saccade_lenx'])
    x2 = np.asarray(data2['saccade_lenx'])
    y1 = np.asarray(data1['saccade_leny'])
    y2 = np.asarray(data2['saccade_leny'])
    vectordiff = []
    for k in range(0, len(path)):
        i, j = np.where(M_assignment == path[k])
        vectordiff.append(
            np.sqrt(
                (x1[int(i)] - x2[int(j)]) ** 2
                + (y1[int(i)] - y2[int(j)]) ** 2
            )
        )
    return vectordiff


def getunnormalised(data1, data2, path, M_assignment):
    args = data1, data2, path, M_assignment
    VecSim = np.median(cal_vectordifferencealongpath(*args))
    DirSim = np.median(cal_angulardifference(*args))
    LenSim = np.median(cal_lengthdifference(*args))
    PosSim = np.median(cal_positiondifference(*args))
    DurSim = np.median(cal_durationdifference(*args))
    return [VecSim, DirSim, LenSim, PosSim, DurSim]


def normaliseresults(unnormalised, sz=(1280, 720)):
    diag = math.sqrt(sz[0] ** 2 + sz[1] ** 2)
    VectorSimilarity = 1 - unnormalised[0] / (2 * diag)
    DirectionSimilarity = 1 - unnormalised[1] / math.pi
    LengthSimilarity = 1 - unnormalised[2] / diag
    PositionSimilarity = 1 - unnormalised[3] / diag
    DurationSimilarity = 1 - unnormalised[4]
    return [
        VectorSimilarity,
        DirectionSimilarity,
        LengthSimilarity,
        PositionSimilarity,
        DurationSimilarity,
    ]


def docomparison(
    fixation_vectors1,
    fixation_vectors2,
    sz=(1280, 720),
    grouping=False,
    TDir=0.0,
    TDur=0.0,
    TAmp=0.0,
):
    """Compare two scanpaths on five similarity dimensions.

    See upstream docstring for details. Note: simplification (`grouping=True`)
    paths from upstream are not vendored here because we never call them; the
    Stony-Brook pipeline always uses `grouping=False`.
    """
    scanpathcomparisons = []
    if (len(fixation_vectors1) >= 3) & (len(fixation_vectors2) >= 3):
        subj1 = gen_scanpath_structure(fixation_vectors1)
        subj2 = gen_scanpath_structure(fixation_vectors2)
        if grouping:
            raise NotImplementedError(
                "grouping=True is not supported in this vendored copy."
            )
        M = cal_vectordifferences(subj1, subj2)
        szM = np.shape(M)
        M_assignment = np.arange(szM[0] * szM[1]).reshape(szM[0], szM[1])
        weightedGraph = createdirectedgraph(szM, M, M_assignment)
        path, _dist = dijkstra(weightedGraph, 0, szM[0] * szM[1] - 1)
        unnormalised = getunnormalised(subj1, subj2, path, M_assignment)
        normal = normaliseresults(unnormalised, sz)
        scanpathcomparisons.append(normal)
    else:
        scanpathcomparisons.append(np.repeat(np.nan, 5))
    return scanpathcomparisons
