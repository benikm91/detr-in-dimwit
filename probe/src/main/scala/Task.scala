package probe

import dataset.Point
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

  /** Which side of the outline the outside door is in: up, down, left or right, as drawn. */
  case EntranceSide extends Task("entrance-side", 4)
  case WiderThanTall extends Task("wider-than-tall", 2)

  case EveryBathroomHasWindow extends Task("every-bathroom-has-window", 2)
  case RoomsWithoutWindow extends Task("rooms-without-window", 6)

  /** How many rooms have a door into the living room. */
  case RoomsOffLiving extends Task("rooms-off-living", 9)

  /** How many doors lie between the two rooms farthest apart, along the fewest doors. */
  case DoorsAcross extends Task("doors-across", 5)

  /** Whether every bathroom can be reached from the entrance without walking through a bedroom. */
  case BathroomsOffBedrooms extends Task("bathrooms-off-bedrooms", 2)

  /** Whether a wardrobe stands in every bedroom: its centre inside the walls the bedroom borders. */
  case EveryBedroomHasWardrobe extends Task("every-bedroom-has-wardrobe", 2)

  def answer(plan: FloorplanGraph): Int =
    val rooms = plan.nodes.indices.filter(at => plan.nodes(at).nodeClass.isNode && !plan.nodes(at).nodeClass.isPlaced)
    def ofClass(wanted: FloorplanClass) = plan.nodes.indices.filter(plan.nodes(_).nodeClass == wanted)
    val bordered = plan.edges.collect { case FloorplanEdge(FloorplanRelationship.Borders, side, room) => (side, room) }
    def roomsBesides(wanted: FloorplanClass) = bordered.filter((side, _) => plan.nodes(side).nodeClass == wanted)
    val roomsOfDoor = roomsBesides(FloorplanClass.Door).groupMap(_._1)(_._2).values
    val throughDoor = roomsOfDoor.flatMap(rooms => for here <- rooms; there <- rooms if here != there yield here -> there).groupMap(_._1)(_._2)
    val windowed = roomsBesides(FloorplanClass.Window).map(_._2).toSet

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

    /** Whether `point` lies inside the walls `room` borders: a ray to the right crosses them an odd
      * number of times. Its doors and windows lie on those walls and are left out.
      */
    def holds(room: Int, point: Point): Boolean =
      val upright = bordered.collect:
        case (side, `room`) if plan.nodes(side).nodeClass == FloorplanClass.OutsideWall || plan.nodes(side).nodeClass == FloorplanClass.InsideWall => plan.nodes(side)
      .filter(wall => wall.start.x == wall.end.x)
      upright.count(wall => wall.start.x > point.x && wall.start.y.min(wall.end.y) < point.y && point.y < wall.start.y.max(wall.end.y)) % 2 == 1

    val outline = ofClass(FloorplanClass.OutsideWall).flatMap(at => Seq(plan.nodes(at).start, plan.nodes(at).end))
    val (left, right, top, bottom) = (outline.map(_.x).min, outline.map(_.x).max, outline.map(_.y).min, outline.map(_.y).max)

    this match
      case Bedrooms  => ofClass(FloorplanClass.Bedroom).size.min(answers - 1)
      case Bathrooms => ofClass(FloorplanClass.Bathroom).size.min(answers - 1)
      case EntranceSide =>
        val door = plan.nodes(ofClass(FloorplanClass.OutsideDoor).head)
        val lying = door.start.y == door.end.y
        if lying then (if door.start.y - top < bottom - door.start.y then 0 else 1)
        else if door.start.x - left < right - door.start.x then 2
        else 3
      case WiderThanTall          => if right - left > bottom - top then 1 else 0
      case EveryBathroomHasWindow => if ofClass(FloorplanClass.Bathroom).forall(windowed) then 1 else 0
      case RoomsWithoutWindow     => rooms.count(!windowed(_)).min(answers - 1)
      case RoomsOffLiving =>
        val living = ofClass(FloorplanClass.Living).toSet
        rooms.count(room => !living(room) && throughDoor.getOrElse(room, Nil).exists(living)).min(answers - 1)
      case DoorsAcross => rooms.flatMap(room => reached(Set(room), _ => true).values).maxOption.getOrElse(0).min(answers - 1)
      case BathroomsOffBedrooms =>
        val entrance = roomsBesides(FloorplanClass.OutsideDoor).map(_._2).toSet
        val reachable = reached(entrance, plan.nodes(_).nodeClass != FloorplanClass.Bedroom).keySet
        if ofClass(FloorplanClass.Bathroom).forall(reachable) then 1 else 0
      case EveryBedroomHasWardrobe =>
        val wardrobeCentres = ofClass(FloorplanClass.Wardrobe).map(at => Point((plan.nodes(at).start.x + plan.nodes(at).end.x) / 2, (plan.nodes(at).start.y + plan.nodes(at).end.y) / 2))
        if ofClass(FloorplanClass.Bedroom).forall(bedroom => wardrobeCentres.exists(holds(bedroom, _))) then 1 else 0
