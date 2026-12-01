package probe

import d2g.floorplan.config.D2GSetup
import d2g.floorplan.model.D2G
import d2g.floorplan.train.SavedParams
import d2s.model.PoolQuery
import d2tok.floorplan.train.D2TokTrainState
import d2tok.floorplangraph.config.D2TokGraphSetup
import d2tok.floorplangraph.eval.GraphTranscriber
import d2tok.floorplantwin.Twin
import d2tok.floorplantwin.eval.TwinTranscriber
import d2tok.floorplantwin.train.D2TokTwinTrainState
import d2tok.model.D2Tok
import d2tok.model.D2TokTwin
import deepwit.checkpointing.TensorTreeCheckpointer
import dimwit.*
import dimwit.tensor.Tensor4
import documentEncoder.Channel
import documentEncoder.Height
import documentEncoder.Width
import syntheticFloorplansDataset.FloorplanClass
import syntheticFloorplansDataset.FloorplanEdges
import syntheticFloorplansDataset.FloorplanGraph
import syntheticFloorplansDataset.FloorplanNodes
import syntheticFloorplansDataset.FloorplanRecord
import syntheticFloorplansDataset.FloorplanRecordBatch

/** Which of a frozen model's states the probe reads. */
enum Reading(val name: String):
  case Encoder extends Reading("encoder")
  case Decoder extends Reading("decoder")
  case Both extends Reading("both")

  /** d2g's prediction rows: at every slot up to the end, a query of the pool as the decoder carries
    * it, having read the nodes before the slot, before it answers the node there.
    */
  case Prediction extends Reading("prediction")

object Reading:
  def named(name: String): Reading = values.find(_.name == name).getOrElse(sys.error(s"no reading named '$name': ${values.map(_.name).mkString(", ")}"))

/** What the decoder of a frozen model reads while it holds its states. */
enum Input(val name: String):

  /** The plan the model writes down itself, from the drawing alone. */
  case Transcribed extends Input("transcribed")

  /** The plan as it was drawn, in the order the model writes. */
  case TeacherForced extends Input("teacher-forced")

object Input:
  def named(name: String): Input = values.find(_.name == name).getOrElse(sys.error(s"no input named '$name': ${values.map(_.name).mkString(", ")}"))

/** A trained transcriber held still: what it writes down for a drawing, and the states it holds
  * while it reads the drawing and writes a plan down.
  */
trait Frozen:

  type Params
  given paramsTree: TensorTree[Params]
  val params: Params

  /** Plans as the decoder reads them. */
  type Records
  given recordsTree: TensorTree[Records]

  val name: String
  val checkpoint: Int
  val features: Int
  /** The side the model reads a drawing at, in pixels. */
  val canvas: Int

  def transcribed(images: Seq[Tensor3[Width, Height, Channel, Float32]]): Seq[FloorplanGraph]

  /** `plans` as the decoder reads them. Plans of a record are put in the order the model writes,
    * `ordered` deciding among nodes of a class; plans the model wrote are in that order already.
    */
  def laidOut(plans: Seq[FloorplanGraph], ordered: Option[Key]): Records

  /** The states `reading` takes of the plans `at`, and which of them hold anything. */
  def states(reading: Reading)(params: Params, images: Tensor4[Plan, Width, Height, Channel, Float32], records: Records, at: Tensor1[Plan, Int32]): (Tensor3[Plan, Context, Feature, Float32], Tensor2[Plan, Context, Bool])

object Frozen:

  /** The newest checkpoint of the run a setup names, read as `model` reads it. */
  def apply(model: String, corpus: syntheticFloorplansDataset.FloorplanCorpus, size: String, order: String, relationshipOrder: String): Frozen = model match
    case "d2g" =>
      FrozenD2G(D2GSetup(corpus, d2s.config.D2SModelConfiguration.named(size)).copy(
        nodeOrder = d2s.floorplan.NodeOrder.named(order),
        relationshipOrder = d2g.floorplan.RelationshipOrder.named(relationshipOrder)
      ))
    case "d2tok-graph" =>
      FrozenD2TokGraph(D2TokGraphSetup(corpus, d2tok.config.D2TokModelConfiguration.named(size)).copy(
        nodeOrder = d2tok.floorplan.SequenceOrder.named(order),
        relationshipOrder = d2tok.floorplangraph.RelationshipOrder.named(relationshipOrder)
      ))
    case "d2tok-twin" =>
      FrozenD2TokTwin(d2tok.floorplantwin.Twin.setup(corpus, d2tok.config.D2TokModelConfiguration.named(size)).copy(
        nodeOrder = d2tok.floorplan.SequenceOrder.named(order),
        relationshipOrder = d2tok.floorplangraph.RelationshipOrder.named(relationshipOrder)
      ))
    case _ => sys.error(s"no frozen model named '$model': d2g, d2tok-graph, d2tok-twin")

/** How many plans a model transcribes in one traced computation. */
private val TranscribedTogether = 32

private def newestOf(root: String) =
  val checkpoints = TensorTreeCheckpointer.latestIn(root).getOrElse(sys.error(s"no training run in $root"))
  println(s"reading ${checkpoints.rootPath}")
  checkpoints

/** The records of the plans `at`. */
private def rowsOf[N: Label, E: Label](records: FloorplanRecordBatch[Plan, N, E], at: Tensor1[Plan, Int32]): FloorplanRecordBatch[Plan, N, E] =
  val plans = Axis[Plan].at(at)
  FloorplanRecordBatch(
    records.nodeClass.slice(plans), records.startX.slice(plans), records.startY.slice(plans), records.endX.slice(plans), records.endY.slice(plans),
    records.relationship.slice(plans), records.subject.slice(plans), records.obj.slice(plans)
  )

/** The states `reading` takes from the encoded `patches` and the decoder's `steps`, along one
  * context, and which of them hold anything: every patch, and the steps that are `written`.
  */
private def inContext[P: Label, S: Label, E: Label](reading: Reading)(patches: Tensor2[P, E, Float32], steps: Tensor2[S, E, Float32], written: Tensor1[S, Bool]): (Tensor2[Context, Feature, Float32], Tensor1[Context, Bool]) =
  val encoded = patches.relabelAll((Axis[Context], Axis[Feature]))
  val everyPatch = Tensor1(Axis[Context]).fromRange(0 until patches.shape(Axis[P])) >=! 0
  val decoded = steps.relabelAll((Axis[Context], Axis[Feature]))
  val decodedWritten = written.relabelTo(Axis[Context])
  reading match
    case Reading.Encoder                      => (encoded, everyPatch)
    case Reading.Decoder | Reading.Prediction => (decoded, decodedWritten)
    case Reading.Both                         => (concatenate(encoded, decoded, Axis[Context]), concatenate(everyPatch, decodedWritten, Axis[Context]))

/** d2g: the patches of its document encoder, and the nodes as its node decoder carries them, which
  * its relationship decoder reads.
  */
class FrozenD2G(setup: D2GSetup) extends Frozen:

  type Params = D2G.Params[Float32]
  given paramsTree: TensorTree[Params] = D2G.Params.tensorTree
  type Records = FloorplanRecordBatch[Plan, d2s.Node, d2g.Edge]
  given recordsTree: TensorTree[Records] = TensorTree.derived

  private val checkpoints = newestOf(setup.checkpointRoot)
  val params = checkpoints.loadLatest[SavedParams].getOrElse(sys.error(s"no checkpoint in ${checkpoints.rootPath}")).params
  private val (nodes, edges) = (Axis[d2s.Node] -> setup.nodeSlots, Axis[d2g.Edge] -> setup.edgeSlots)
  private val transcriber = d2g.floorplan.eval.Transcriber(nodes, edges, TranscribedTogether)

  val name = "d2g"
  val checkpoint = checkpoints.iterations.last
  val features = setup.embedding
  val canvas = setup.canvas

  def transcribed(images: Seq[Tensor3[Width, Height, Channel, Float32]]): Seq[FloorplanGraph] =
    images.grouped(TranscribedTogether).flatMap(transcriber(params, _)).toSeq

  def laidOut(plans: Seq[FloorplanGraph], ordered: Option[Key]): Records =
    val records = FloorplanRecordBatch.of(plans, Axis[Plan], nodes, edges)
    ordered.fold(records)(records.permuted(_, nodes, edges, setup.nodeOrder.classRank, setup.relationshipOrder.kindRank))

  def states(reading: Reading)(params: Params, images: Tensor4[Plan, Width, Height, Channel, Float32], records: Records, at: Tensor1[Plan, Int32]): (Tensor3[Plan, Context, Feature, Float32], Tensor2[Plan, Context, Bool]) =
    val model = D2G(params)
    val anyQuery = Tensor1(Axis[PoolQuery], VType[Int32]).fromArray(Array(0))
    val slots = Tensor1(nodes.axis).fromRange(0 until nodes.size)
    val asked = rowsOf(records, at)
    zipvmap(Axis[Plan])(images.slice(Axis[Plan].at(at)), asked.nodeClass, asked.startX, asked.startY, asked.endX, asked.endY):
      case (image, nodeClass, startX, startY, endX, endY) =>
        val patches = model.encodeDocument(image)
        val (carried, answering) = model.set.decoded(patches, FloorplanNodes(nodeClass, startX, startY, endX, endY), anyQuery)
        val written = !(nodeClass elementEquals_! FloorplanClass.NoNode.id)
        reading match
          case Reading.Prediction => inContext(reading)(patches, answering.squeeze(Axis[PoolQuery]), slots <=! written.asInt(VType[Int32]).sum)
          case _                  => inContext(reading)(patches, carried, written)

/** d2tok-graph: the patches of its document encoder, and its decoder's state at every word of the
  * nodes, from the start up to the last word of the last node. The words of the relationships come
  * after and are left out: they would spell out what the probe asks.
  */
class FrozenD2TokGraph(setup: D2TokGraphSetup) extends Frozen:

  type Params = D2Tok.Params[Float32]
  given paramsTree: TensorTree[Params] = D2Tok.Params.tensorTree
  type Records = FloorplanRecordBatch[Plan, d2tok.Node, d2tok.Relationship]
  given recordsTree: TensorTree[Records] = TensorTree.derived

  private val checkpoints = newestOf(setup.checkpointRoot)
  val params = checkpoints.loadLatest[D2TokTrainState].getOrElse(sys.error(s"no checkpoint in ${checkpoints.rootPath}")).params
  private val (nodes, relationships) = (Axis[d2tok.Node] -> setup.corpus.maxNodes, Axis[d2tok.Relationship] -> setup.corpus.maxRelationships)
  private val tokens = Axis[d2tok.Token] -> setup.tokens
  private val transcriber = GraphTranscriber(setup, TranscribedTogether)

  val name = "d2tok-graph"
  val checkpoint = checkpoints.iterations.last
  val features = setup.embedding
  val canvas = setup.canvas

  def transcribed(images: Seq[Tensor3[Width, Height, Channel, Float32]]): Seq[FloorplanGraph] =
    images.grouped(TranscribedTogether).flatMap(transcriber(params, _)).toSeq

  def laidOut(plans: Seq[FloorplanGraph], ordered: Option[Key]): Records =
    val records = FloorplanRecordBatch.of(plans, Axis[Plan], nodes, relationships)
    ordered.fold(records)(records.permuted(_, nodes, relationships, setup.nodeClassRank, setup.relationshipOrder.kindRank))

  def states(reading: Reading)(params: Params, images: Tensor4[Plan, Width, Height, Channel, Float32], records: Records, at: Tensor1[Plan, Int32]): (Tensor3[Plan, Context, Feature, Float32], Tensor2[Plan, Context, Bool]) =
    require(reading != Reading.Prediction, s"$name has no prediction rows: every word it reads also predicts the next")
    val model = D2Tok(params)
    val positions = Tensor1(tokens.axis).fromRange(0 until tokens.size)
    val asked = rowsOf(records, at)
    zipvmap(Axis[Plan])(images.slice(Axis[Plan].at(at)), asked.nodeClass, asked.startX, asked.startY, asked.endX, asked.endY, asked.relationship, asked.subject, asked.obj):
      case (image, nodeClass, startX, startY, endX, endY, relationship, subject, obj) =>
        val record = FloorplanRecord(FloorplanNodes(nodeClass, startX, startY, endX, endY), FloorplanEdges(relationship, subject, obj))
        val (written, _) = setup.words.written(record, tokens)
        val read = concatenate(Tensor0(setup.words.start).prependAxis(tokens.axis), written.slice(tokens.axis.at(0 until tokens.size - 1)), tokens.axis)
        val patches = model.encodeDocument(image)
        val nodeWords = (!(nodeClass elementEquals_! FloorplanClass.NoNode.id)).asInt(VType[Int32]).sum * setup.words.perNode
        inContext(reading)(patches, model.carried(patches, read), positions <=! nodeWords)

/** d2tok-twin: the patches of its document encoder, and its node decoder's state at every word of
  * the nodes, as for d2tok-graph. Its relationship decoder writes after them and is left out.
  */
class FrozenD2TokTwin(setup: D2TokGraphSetup) extends Frozen:

  type Params = D2TokTwin.Params[Float32]
  given paramsTree: TensorTree[Params] = D2TokTwin.Params.tensorTree
  type Records = FloorplanRecordBatch[Plan, d2tok.Node, d2tok.Relationship]
  given recordsTree: TensorTree[Records] = TensorTree.derived

  private val checkpoints = newestOf(setup.checkpointRoot)
  val params = checkpoints.loadLatest[D2TokTwinTrainState].getOrElse(sys.error(s"no checkpoint in ${checkpoints.rootPath}")).params
  private val (nodes, relationships) = (Axis[d2tok.Node] -> setup.corpus.maxNodes, Axis[d2tok.Relationship] -> setup.corpus.maxRelationships)
  private val nodeTokens = Axis[d2tok.Token] -> Twin.nodeTokens(setup)
  private val transcriber = TwinTranscriber(setup, TranscribedTogether)

  val name = Twin.Model
  val checkpoint = checkpoints.iterations.last
  val features = setup.embedding
  val canvas = setup.canvas

  def transcribed(images: Seq[Tensor3[Width, Height, Channel, Float32]]): Seq[FloorplanGraph] =
    images.grouped(TranscribedTogether).flatMap(transcriber(params, _)).toSeq

  def laidOut(plans: Seq[FloorplanGraph], ordered: Option[Key]): Records =
    val records = FloorplanRecordBatch.of(plans, Axis[Plan], nodes, relationships)
    ordered.fold(records)(records.permuted(_, nodes, relationships, setup.nodeClassRank, setup.relationshipOrder.kindRank))

  def states(reading: Reading)(params: Params, images: Tensor4[Plan, Width, Height, Channel, Float32], records: Records, at: Tensor1[Plan, Int32]): (Tensor3[Plan, Context, Feature, Float32], Tensor2[Plan, Context, Bool]) =
    require(reading != Reading.Prediction, s"$name has no prediction rows: every word it reads also predicts the next")
    val model = D2TokTwin(params)
    val positions = Tensor1(nodeTokens.axis).fromRange(0 until nodeTokens.size)
    val asked = rowsOf(records, at)
    zipvmap(Axis[Plan])(images.slice(Axis[Plan].at(at)), asked.nodeClass, asked.startX, asked.startY, asked.endX, asked.endY):
      case (image, nodeClass, startX, startY, endX, endY) =>
        val (written, _) = setup.words.nodesWritten(FloorplanNodes(nodeClass, startX, startY, endX, endY), nodeTokens)
        val read = concatenate(Tensor0(setup.words.start).prependAxis(nodeTokens.axis), written.slice(nodeTokens.axis.at(0 until nodeTokens.size - 1)), nodeTokens.axis)
        val patches = model.nodes.encodeDocument(image)
        val nodeWords = (!(nodeClass elementEquals_! FloorplanClass.NoNode.id)).asInt(VType[Int32]).sum * setup.words.perNode
        inContext(reading)(patches, model.nodes.carried(patches, read), positions <=! nodeWords)
