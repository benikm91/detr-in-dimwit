package probe

import syntheticFloorplansDataset.FloorplanClass
import syntheticFloorplansDataset.FloorplanEdge
import syntheticFloorplansDataset.FloorplanGraph
import syntheticFloorplansDataset.FloorplanRelationship

/** A question about a whole floor plan that no transcriber was trained to answer, read off its
  * record. A count is answered as a class of its own up to `answers - 1`, which also stands for
  * every count above it.
  */
enum Task(val name: String, val answers: Int):

  case Bedrooms extends Task("bedrooms", 5)
  case Bathrooms extends Task("bathrooms", 4)

  /** How many doors lie between the two rooms farthest apart, along the fewest doors. */
  case DoorsAcross extends Task("doors-across", 5)

  case EveryBedroomHasWindow extends Task("every-bedroom-has-window", 2)

  /** Whether every bathroom can be reached from the entrance without walking through a bedroom. */
  case BathroomsOffBedrooms extends Task("bathrooms-off-bedrooms", 2)

  def answer(plan: FloorplanGraph): Int =
    val rooms = plan.nodes.indices.filter(at => plan.nodes(at).nodeClass.isNode && !plan.nodes(at).nodeClass.isPlaced)
    def ofClass(wanted: FloorplanClass) = rooms.filter(plan.nodes(_).nodeClass == wanted)
    val bordered = plan.edges.collect { case FloorplanEdge(FloorplanRelationship.Borders, side, room) => (side, room) }
    def roomsBesides(wanted: FloorplanClass) = bordered.filter((side, _) => plan.nodes(side).nodeClass == wanted)
    val roomsOfDoor = roomsBesides(FloorplanClass.Door).groupMap(_._1)(_._2).values
    val throughDoor = roomsOfDoor.flatMap(rooms => for here <- rooms; there <- rooms if here != there yield here -> there).groupMap(_._1)(_._2)

    /** The rooms reached from `from` through doors, walking on only from rooms that are
      * `passable`, by how many doors each takes.
      */
    def reached(from: Set[Int], passable: Int => Boolean): Map[Int, Int] =
      Iterator.iterate((Map.empty[Int, Int], from, 0)):
        case (reached, frontier, doors) =>
          val nowReached = reached ++ frontier.map(_ -> doors)
          (nowReached, frontier.filter(passable).flatMap(throughDoor.getOrElse(_, Nil)).diff(nowReached.keySet), doors + 1)
      .find(_._2.isEmpty)
      .get
      ._1

    this match
      case Bedrooms              => ofClass(FloorplanClass.Bedroom).size.min(answers - 1)
      case Bathrooms             => ofClass(FloorplanClass.Bathroom).size.min(answers - 1)
      case DoorsAcross           => rooms.flatMap(room => reached(Set(room), _ => true).values).maxOption.getOrElse(0).min(answers - 1)
      case EveryBedroomHasWindow => if ofClass(FloorplanClass.Bedroom).forall(roomsBesides(FloorplanClass.Window).map(_._2).contains) then 1 else 0
      case BathroomsOffBedrooms =>
        val entrance = roomsBesides(FloorplanClass.OutsideDoor).map(_._2).toSet
        val reachable = reached(entrance, plan.nodes(_).nodeClass != FloorplanClass.Bedroom).keySet
        if ofClass(FloorplanClass.Bathroom).forall(reachable) then 1 else 0
