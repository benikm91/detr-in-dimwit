package d2gpointer.floorplan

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

  /** As [[ByKind]], and what borders the rooms kind of room by kind of room, in the order of their
    * classes: which of several bedrooms a wall borders has to be said while bedrooms are all there
    * is to say.
    */
  case ByRoomKind

  /** The rank of a relationship by what it is and the classes of the nodes it relates, by which
    * [[syntheticFloorplansDataset.FloorplanRecordBatch.permuted]] lays a target out in this order.
    */
  def kindRank: FloorplanKindRank = this match
    case Free       => FloorplanKindRank.anyKind
    case ByKind     => FloorplanKindRank.of:
        case (FloorplanRelationship.In, FloorplanClass.Window, _) => 1f
        case (FloorplanRelationship.In, _, _)                     => 2f
        case (FloorplanRelationship.Borders, _, _)                => 3f
        case _                                                    => 0f
    case ByRoomKind => FloorplanKindRank.of:
        case (FloorplanRelationship.In, FloorplanClass.Window, _) => 1f
        case (FloorplanRelationship.In, _, _)                     => 2f
        case (FloorplanRelationship.Borders, _, room)             => 3f + room.id
        case _                                                    => 0f

object RelationshipOrder:

  /** The order a run names on its command line. */
  def named(name: String): RelationshipOrder = name match
    case "free"         => Free
    case "by-kind"      => ByKind
    case "by-room-kind" => ByRoomKind
    case other          => sys.error(s"no relationship order named '$other': free, by-kind, by-room-kind")
