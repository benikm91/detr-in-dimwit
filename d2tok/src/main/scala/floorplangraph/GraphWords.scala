package d2tok.floorplangraph

import d2tok.*
import d2tok.floorplan.Words
import dimwit.*
import syntheticFloorplansDataset.FloorplanClass
import syntheticFloorplansDataset.FloorplanEdge
import syntheticFloorplansDataset.FloorplanEdges
import syntheticFloorplansDataset.FloorplanGraph
import syntheticFloorplansDataset.FloorplanNode
import syntheticFloorplansDataset.FloorplanNodes
import syntheticFloorplansDataset.FloorplanRecord
import syntheticFloorplansDataset.FloorplanRelationship

import scala.language.implicitConversions

/** The language a floor plan's record and its relationships are written in, for records of up to
  * `nodes` nodes on a canvas of `canvas` pixels a side.
  *
  * The nodes come first, each its number and then its words in [[Words]], numbered 0, 1, 2, … as
  * they are written. Each relationship follows as a type word and the numbers of the two nodes it
  * links. Then a word ends the record. The words of [[Words]] keep their numbers, so its start and
  * end are this language's too.
  *
  * Written as two sequences instead, the nodes end, and then the relationships end on their own.
  */
class GraphWords(canvas: Int, nodes: Int):

  val nodeWords: Words = Words(canvas)
  export nodeWords.{end, start}

  private val relationships = FloorplanRelationship.values.filter(_.isRelationship).toSeq
  private val firstType = nodeWords.size
  private val firstNumber = firstType + relationships.size

  val size: Int = firstNumber + nodes

  /** The words every node writes: its number, then its words. */
  val perNode: Int = 1 + nodeWords.perNode

  /** The words every relationship writes: its type, and the numbers of the two nodes it links. */
  val perRelationship: Int = 3

  /** How many positions the words of up to `nodes` nodes and `relationships` relationships take,
    * the end among them.
    */
  def tokens(nodes: Int, relationships: Int): Int = nodes * perNode + relationships * perRelationship + 1

  /** The words of a record laid out along `Node` and `Relationship`, and then its end, the positions
    * after it ending it again; and how many words it takes, its end among them.
    */
  def written(record: FloorplanRecord[Node, Relationship], tokens: AxisExtent[Token]): (Tensor1[Token, Int32], Tensor0[Int32]) =
    val (nodeSlots, relationshipSlots) = (record.nodes.nodeClass.shape(Axis[Node]), record.edges.relationship.shape(Axis[Relationship]))
    require(tokens.size == this.tokens(nodeSlots, relationshipSlots), s"$nodeSlots nodes and $relationshipSlots relationships are written in ${this.tokens(nodeSlots, relationshipSlots)} words, not ${tokens.size}")
    val (ofNodes, saidOfNodes) = numbered(record.nodes)
    val (ofRelationships, saidOfRelationships) = linking(record.edges)
    inSequence(concatenate(inLine(ofNodes), inLine(ofRelationships), Axis[Token]), concatenate(inLine(saidOfNodes), inLine(saidOfRelationships), Axis[Token]), end)

  /** The words of a record's nodes alone, then their end, as [[written]] lays them out. */
  def nodesWritten(nodes: FloorplanNodes[Node], tokens: AxisExtent[Token]): (Tensor1[Token, Int32], Tensor0[Int32]) =
    val slots = nodes.nodeClass.shape(Axis[Node])
    require(tokens.size == this.tokens(slots, 0), s"$slots nodes are written in ${this.tokens(slots, 0)} words, not ${tokens.size}")
    val (words, said) = numbered(nodes)
    inSequence(inLine(words), inLine(said), end)

  /** The words of a record's relationships alone, then their end, as [[written]] lays them out. */
  def relationshipsWritten(edges: FloorplanEdges[Relationship], tokens: AxisExtent[Token]): (Tensor1[Token, Int32], Tensor0[Int32]) =
    val slots = edges.relationship.shape(Axis[Relationship])
    require(tokens.size == this.tokens(0, slots), s"$slots relationships are written in ${this.tokens(0, slots)} words, not ${tokens.size}")
    val (words, said) = linking(edges)
    inSequence(inLine(words), inLine(said), end)

  /** Every node's words along `Part` — its number, then its words in [[Words]] — and which of them
    * it says.
    */
  private def numbered(nodes: FloorplanNodes[Node]): (Tensor2[Node, Part, Int32], Tensor2[Node, Part, Bool]) =
    val (ofNodes, saidOfNodes) = nodeWords.ofNodes(nodes)
    val number = Tensor1(Axis[Node]).fromRange(0 until nodes.nodeClass.shape(Axis[Node])) +! firstNumber
    val isNode = !(nodes.nodeClass elementEquals_! FloorplanClass.NoNode.id)
    (concatenate(number.appendAxis(Axis[Part]), ofNodes, Axis[Part]), concatenate(isNode.appendAxis(Axis[Part]), saidOfNodes, Axis[Part]))

  /** Every relationship's words along `Part` — its type, then the numbers of the nodes it links —
    * and which of them it says.
    */
  private def linking(edges: FloorplanEdges[Relationship]): (Tensor2[Relationship, Part, Int32], Tensor2[Relationship, Part, Bool]) =
    val isRelationship = !(edges.relationship elementEquals_! FloorplanRelationship.NoRelationship.id)
    zipvmap(Axis[Relationship])(edges.relationship +! (firstType - 1), edges.subject +! firstNumber, edges.obj +! firstNumber, isRelationship):
      case (typed, subject, obj, said) => (stack(Seq(typed, subject, obj), Axis[Part]), stack(Seq(said, said, said), Axis[Part]))

  private def inLine[Row: Label, W](byRow: Tensor2[Row, Part, W]): Tensor1[Token, W] =
    byRow.flatten((Axis[Row], Axis[Part])).relabel(Axis[Row |*| Part] -> Axis[Token])

  /** The record `words` write, up to their end, or to the first word that does not fit where it
    * stands: a node whose number is not the next one does not, and neither does a relationship
    * naming a node that was not written.
    */
  def read(words: Seq[Int]): FloorplanGraph =
    val drawn = readNodes(words)
    FloorplanGraph(drawn, readRelationships(words.drop(drawn.size * perNode), drawn.size))

  /** The nodes `words` write, up to the first that does not fit. */
  def readNodes(words: Seq[Int]): Seq[FloorplanNode] =
    Iterator.unfold((words, 0)):
      case (number +: rest, next) if number == firstNumber + next =>
        nodeWords.read(rest).headOption.map(node => (node, (rest.drop(nodeWords.perNode), next + 1)))
      case _ => None
    .toSeq

  /** The relationships `words` write between `drawn` nodes, up to the first that does not fit. */
  def readRelationships(words: Seq[Int], drawn: Int): Seq[FloorplanEdge] =
    def namesNode(word: Int) = word >= firstNumber && word - firstNumber < drawn
    Iterator.unfold(words):
      case typed +: subject +: obj +: rest if typed >= firstType && typed < firstNumber && namesNode(subject) && namesNode(obj) =>
        Some((FloorplanEdge(relationships(typed - firstType), subject - firstNumber, obj - firstNumber), rest))
      case _ => None
    .toSeq
