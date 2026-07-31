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

#include "arcflare/MetricType.hpp"
#include "arcflare/VectorRecord.hpp"
#include "arcflare/SIMDUtils.hpp"
#include "arcflare/SignDistance.hpp"
#include "arcflare/RoutingPQ.hpp"
#include "arcflare/AsymDistTable.hpp"
#include "arcflare/AsymDist.hpp"
#include "arcflare/SearchContext.hpp"
#include "arcflare/SoAGraph.hpp"
#include "arcflare/AlphaRNGPruner.hpp"
#include "arcflare/BeamSearcher.hpp"
#include "arcflare/SignQuantizer.hpp"
#include "arcflare/SRHT.hpp"
#include "arcflare/KMeansCentering.hpp"
#include "arcflare/PCAProjector.hpp"
#include "arcflare/Index.hpp"
