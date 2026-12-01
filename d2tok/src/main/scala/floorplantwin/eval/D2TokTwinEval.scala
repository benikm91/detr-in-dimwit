package d2tok.floorplantwin.eval

import d2tok.*
import d2tok.floorplangraph.config.*
import d2tok.floorplantwin.Twin
import d2tok.floorplantwin.train.D2TokTwinTrainState
import d2tok.model.*
import dataset.DrawingDataset.Split
import dataset.Metrics
import dataset.RecordScoring
import dataset.Runs
import dataset.Tolerances
import deepwit.attention.KVCache
import deepwit.checkpointing.TensorTreeCheckpointer
import dimwit.*
import dimwit.tensor.Tensor4
import syntheticFloorplansDataset.FloorplanGraph
import syntheticFloorplansDataset.FloorplanScoring
import syntheticFloorplansDataset.FloorplanTranscripts
import syntheticFloorplansDataset.SyntheticFloorplans

import scala.language.implicitConversions

/** Scores the newest run of a setup on a whole split, nodes and relationships, as d2tok-graph is
  * scored: on the validation split every checkpoint, the last first; on the test split the last alone.
  */
def scoreTwinTranscriber(setup: D2TokGraphSetup, size: String, split: Split): Unit =
  dimwit.initialize()

  val checkpoints = TensorTreeCheckpointer.latestIn(setup.checkpointRoot).getOrElse(sys.error(s"no training run in ${setup.checkpointRoot}"))
  println(s"reading ${checkpoints.rootPath}")
  val data = SyntheticFloorplans.open(Axis[Width], Axis[Height], Axis[Channel], Axis[Node], Axis[Relationship])(setup.corpus, split, setup.canvas)
  println(s"${data.numSamples} plans\n")

  val transcriber = TwinTranscriber(setup, TranscribedTogether)

  /** Every plan of the split transcribed by a model, beside the record it was drawn from. */
  def transcribed(params: D2TokTwin.Params[Float32]): Seq[(FloorplanGraph, FloorplanGraph)] =
    data.samples
      .grouped(TranscribedTogether)
      .flatMap(batch => batch.map(sample => FloorplanGraph.of(sample.target)).zip(transcriber(params, batch.map(_.image))))
      .toSeq

  val csv = Metrics.Csv(Twin.Model, setup.corpus.name, size, split, Runs.parameters(checkpoints.loadLatest[D2TokTwinTrainState].get.params), Runs.trainingSeconds(checkpoints.rootPath))
  println(s"writing to ${csv.path}")

  val scored = split match
    case Split.Test => Seq(checkpoints.iterations.last)
    case _          => checkpoints.iterations.reverse
  scored.foreach: step =>
    println(s"scoring checkpoint $step")
    val plans = transcribed(checkpoints.load[D2TokTwinTrainState](step).getOrElse(sys.error(s"no checkpoint $step")).params)
    val measured = Tolerances.map(tolerance => Metrics.Row(step, None, tolerance, plans.map((target, written) => FloorplanScoring.score(target, written, tolerance / setup.canvas))))
    csv.append(measured)
    if step == checkpoints.iterations.last then
      measured.foreach(row => RecordScoring.reportAt(row.tolerance, row.scored))
      println(s"transcripts written to ${FloorplanTranscripts.write(Twin.Model, setup.corpus, size, split, step, setup.canvas, plans)}")

/** Writes a plan's nodes, word by word and greedily, then its relationships, reading the node words
  * as the node decoder carried them. `drawings` is how many plans one traced computation writes; a
  * call handing over fewer is filled up and read back short again.
  */
class TwinTranscriber(setup: D2TokGraphSetup, drawings: Int):

  private trait Drawing derives Label

  private val (nodeTokens, relationshipTokens) = (Axis[Token] -> Twin.nodeTokens(setup), Axis[Token] -> Twin.relationshipTokens(setup))
  private val jitTranscribe = jit(transcribe)

  /** The words `model` writes greedily from the start, `step` scoring the word at a position from
    * the word before it and what was written.
    */
  private def greedily(tokens: AxisExtent[Token], nothingWritten: List[KVCache[Token, Float32]])(
      step: (List[KVCache[Token, Float32]], Tensor0[Int32], Tensor0[Int32]) => (Tensor1[Word, Float32], List[KVCache[Token, Float32]])
  ): Tensor1[Token, Int32] =
    val (_, written) = scan(Axis[Token])((nothingWritten, Tensor0(setup.words.start)), Tensor1(tokens.axis).fromRange(0 until tokens.size)):
      case ((written, previous), position) =>
        val (scores, nowWritten) = step(written, position, previous)
        val word = scores.argmax(Axis[Word])
        ((nowWritten, word), word)
    written

  private def transcribe(params: D2TokTwin.Params[Float32], documents: Tensor4[Drawing, Width, Height, Channel, Float32]): (Tensor2[Drawing, Token, Int32], Tensor2[Drawing, Token, Int32]) =
    val model = D2TokTwin(params)
    documents.vmap(Axis[Drawing]): document =>
      val encoded = model.nodes.encodeDocument(document)
      val documentCache = model.nodes.read(encoded)
      val nodeWords = greedily(nodeTokens, model.nodes.nothingWritten(nodeTokens)): (written, position, previous) =>
        model.nodes.answerAt(documentCache, written, position, previous)

      val read = concatenate(Tensor0(setup.words.start).prependAxis(Axis[Token]), nodeWords.slice(Axis[Token].at(0 until nodeTokens.size - 1)), Axis[Token])
      val carried = model.nodes.carried(encoded, read)
      val positions = Tensor1(nodeTokens.axis).fromRange(0 until nodeTokens.size)
      val firstEnd = where_!(nodeWords elementEquals_! setup.words.end, positions, nodeTokens.size).min
      val readable = model.readableNodeWords(carried, firstEnd + 1)
      val sources = model.read(encoded, carried)
      val relationshipWords = greedily(relationshipTokens, model.nothingWritten(relationshipTokens)): (written, position, previous) =>
        model.answerAt(sources, readable, written, position, previous)
      (nodeWords, relationshipWords)

  /** The words the model writes for every document, nodes and relationships, the positions after
    * each end among them.
    */
  def written(params: D2TokTwin.Params[Float32], documents: Seq[Tensor3[Width, Height, Channel, Float32]]): Seq[(Seq[Int], Seq[Int])] =
    require(documents.nonEmpty, "there is nothing to transcribe")
    require(documents.size <= drawings, s"${documents.size} drawings do not fit in a batch of $drawings")
    val (nodeWords, relationshipWords) = jitTranscribe(params, stack(documents.padTo(drawings, documents.last), Axis[Drawing]))
    nodeWords.toArray.zip(relationshipWords.toArray).take(documents.size).map((n, r) => (n.toSeq, r.toSeq)).toSeq

  /** The records the written words read as. */
  def apply(params: D2TokTwin.Params[Float32], documents: Seq[Tensor3[Width, Height, Channel, Float32]]): Seq[FloorplanGraph] =
    written(params, documents).map: (nodeWords, relationshipWords) =>
      val drawn = setup.words.readNodes(nodeWords)
      FloorplanGraph(drawn, setup.words.readRelationships(relationshipWords, drawn.size))

/** How many plans are transcribed together: one traced computation, so what the split costs in
  * calls rather than in work.
  */
private val TranscribedTogether = 32
