package d2g.floorplan

import syntheticFloorplansDataset.FloorplanClass
import syntheticFloorplansDataset.FloorplanKindRank
import syntheticFloorplansDataset.FloorplanRelationship

/** The order a floor plan's relationships are written down in, one at a time, once its nodes are. */
enum RelationshipOrder:

  /** Any order: a record's relationships are a set. */
  case Free

  /** Kind by kind — walls joined to walls, then windows in their walls, then doors in theirs, then
    * what borders the rooms — and in any order within a kind.
    */
  case ByKind

  /** The rank of a relationship by what it is and the classes of the nodes it relates, by which
    * [[syntheticFloorplansDataset.FloorplanRecordBatch.permuted]] lays a target out in this order.
    */
  def kindRank: FloorplanKindRank = this match
    case Free   => FloorplanKindRank.anyKind
    case ByKind => FloorplanKindRank.of:
        case (FloorplanRelationship.In, FloorplanClass.Window, _) => 1f
        case (FloorplanRelationship.In, _, _)                     => 2f
        case (FloorplanRelationship.Borders, _, _)                => 3f
        case _                                                    => 0f

object RelationshipOrder:

  /** The order a run names on its command line. */
  def named(name: String): RelationshipOrder = name match
    case "free"    => Free
    case "by-kind" => ByKind
    case other     => sys.error(s"no relationship order named '$other': free, by-kind")
