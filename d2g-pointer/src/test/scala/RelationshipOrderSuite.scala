import d2gpointer.*
import d2gpointer.floorplan.RelationshipOrder
import d2s.floorplan.NodeOrder
import dimwit.*
import syntheticFloorplansDataset.FloorplanClass
import syntheticFloorplansDataset.FloorplanEdge
import syntheticFloorplansDataset.FloorplanGraph
import syntheticFloorplansDataset.FloorplanNode
import syntheticFloorplansDataset.FloorplanRecordBatch
import syntheticFloorplansDataset.FloorplanRelationship

class RelationshipOrderSuite extends munit.FunSuite:

  override def beforeAll(): Unit = dimwit.initialize()

  private trait Plan derives Label

  test("a record laid out by kind writes the joined walls, then the windows in theirs, then the doors, then the borders of the rooms, in any order within a kind"):
    def node(nodeClass: FloorplanClass, x0: Float, y0: Float, x1: Float, y1: Float) = FloorplanNode(nodeClass, dataset.Point(x0, y0), dataset.Point(x1, y1))
    val plan = FloorplanGraph(
      Seq(
        node(FloorplanClass.Door, 0.5f, 0.4f, 0.5f, 0.5f),
        node(FloorplanClass.OutsideWall, 0.1f, 0.1f, 0.9f, 0.1f),
        node(FloorplanClass.Window, 0.3f, 0.1f, 0.5f, 0.1f),
        node(FloorplanClass.OutsideWall, 0.9f, 0.1f, 0.9f, 0.9f),
        node(FloorplanClass.InsideWall, 0.5f, 0.1f, 0.5f, 0.9f),
        node(FloorplanClass.OutsideDoor, 0.9f, 0.4f, 0.9f, 0.5f),
        node(FloorplanClass.Living, 0f, 0f, 0f, 0f)
      ),
      Seq(
        FloorplanEdge(FloorplanRelationship.In, 0, 4),
        FloorplanEdge(FloorplanRelationship.In, 2, 1),
        FloorplanEdge(FloorplanRelationship.Joined, 1, 3),
        FloorplanEdge(FloorplanRelationship.In, 5, 3),
        FloorplanEdge(FloorplanRelationship.Borders, 4, 6),
        FloorplanEdge(FloorplanRelationship.Joined, 1, 4),
        FloorplanEdge(FloorplanRelationship.Borders, 2, 6)
      )
    )
    val (nodes, edges) = (Axis[Node] -> 9, Axis[Edge] -> 9)
    val laid = FloorplanRecordBatch.of(Seq(plan), Axis[Plan], nodes, edges)
    def kind(graph: FloorplanGraph, edge: FloorplanEdge) = (edge.relationship, graph.nodes(edge.subject).nodeClass) match
      case (FloorplanRelationship.Borders, _)                => "borders"
      case (FloorplanRelationship.In, FloorplanClass.Window) => "window"
      case (FloorplanRelationship.In, _)                     => "door"
      case _                                                 => "joined"
    val orders = (1 to 10).map: seed =>
      val written = FloorplanGraph.of(laid.permuted(Random.Key(seed), nodes, edges, NodeOrder.WallsFirst.classRank, RelationshipOrder.ByKind.kindRank)).head
      assertEquals(written.edges.map(kind(written, _)), Seq("joined", "joined", "window", "door", "door", "borders", "borders"), s"seed $seed")
      written.edges.map(edge => (written.nodes(edge.subject), written.nodes(edge.obj)))
    assert(orders.distinct.size > 1, "the relationships of a kind come in either order")

  test("a record laid out by kind of room writes the borders of one kind of room after those of another, the rooms of a kind mixed"):
    val walls = (1 to 4).map(at => FloorplanNode(FloorplanClass.OutsideWall, dataset.Point(0.1f * at, 0.1f), dataset.Point(0.1f * at, 0.9f)))
    val rooms = Seq(FloorplanClass.Bedroom, FloorplanClass.Kitchen, FloorplanClass.Bedroom, FloorplanClass.Living)
      .map(FloorplanNode(_, dataset.Point(0f, 0f), dataset.Point(0f, 0f)))
    val borders = for wall <- walls.indices; room <- rooms.indices yield FloorplanEdge(FloorplanRelationship.Borders, wall, walls.size + room)
    val plan = FloorplanGraph(walls ++ rooms, FloorplanEdge(FloorplanRelationship.Joined, 0, 1) +: borders)
    val (nodes, edges) = (Axis[Node] -> 9, Axis[Edge] -> 18)
    val laid = FloorplanRecordBatch.of(Seq(plan), Axis[Plan], nodes, edges)
    val bedrooms = (1 to 10).map: seed =>
      val written = FloorplanGraph.of(laid.permuted(Random.Key(seed), nodes, edges, NodeOrder.WallsFirst.classRank, RelationshipOrder.ByRoomKind.kindRank)).head
      assertEquals(written.edges.head.relationship, FloorplanRelationship.Joined, s"seed $seed")
      assertEquals(
        written.edges.tail.map(edge => written.nodes(edge.obj).nodeClass),
        Seq.fill(4)(FloorplanClass.Living) ++ Seq.fill(4)(FloorplanClass.Kitchen) ++ Seq.fill(8)(FloorplanClass.Bedroom),
        s"seed $seed"
      )
      written.edges.takeRight(8).map(_.obj)
    assert(bedrooms.exists(named => named != named.sorted && named != named.sorted.reverse), "the two bedrooms are not written one after the other")
