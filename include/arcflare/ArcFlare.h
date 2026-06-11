// include/arcflare/ArcFlare.h
// Umbrella header for the ArcFlare standalone ANN library.
// External code needs only this one include; all ArcFlare components are brought in transitively.
// clangd may report "unused include" warnings — these are intentional; every component is part of the public API.
//
// Component groups:
//   Core distance:  MetricType, SignDistance, AsymDist, AsymDistTable, SIMDUtils
//   Quantization:   SignQuantizer (SRHT + 2-bit sign/magnitude encoding), SRHT, VectorRecord
//   Routing:        RoutingPQ (K=16 4-bit global PQ, vpshufb batch kernel)
//   Graph & search: SoAGraph, BeamSearcher, AlphaRNGPruner, SearchContext
//   Clustering:     KMeansCentering, PCAProjector
//   Index:          Index (public API entry point)
#pragma once

#include "arcflare/MetricType.h"
#include "arcflare/VectorRecord.h"
#include "arcflare/SIMDUtils.h"
#include "arcflare/SignDistance.h"
#include "arcflare/RoutingPQ.h"
#include "arcflare/AsymDistTable.h"
#include "arcflare/AsymDist.h"
#include "arcflare/SearchContext.h"
#include "arcflare/SoAGraph.h"
#include "arcflare/AlphaRNGPruner.h"
#include "arcflare/BeamSearcher.h"
#include "arcflare/SignQuantizer.h"
#include "arcflare/SRHT.h"
#include "arcflare/KMeansCentering.h"
#include "arcflare/PCAProjector.h"
#include "arcflare/Index.h"
