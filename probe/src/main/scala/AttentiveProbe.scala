package probe

import deepwit.activation.gelu
import deepwit.attention.AttentionMask
import deepwit.attention.AttentionScore
import deepwit.attention.MultiHeadAttention
import deepwit.attention.MultiHeadCustomAttention
import deepwit.base.AffineLayer
import deepwit.init.Init
import deepwit.normalization.LayerNorm
import dimwit.*

trait Plan derives Label // A floor plan of a batch
trait Context derives Label // A state a frozen model holds for a plan: a patch of the drawing or a step of its decoder
trait Feature derives Label // The vector space of those states, which the probe reads in
trait Source derives Label // A part of the model the states come from: its encoder, or one of its decoders
trait Asked derives Label // The probe's own query
trait Widened derives Label // The space the probe's MLP mixes a feature in
trait Answer derives Label // What a task can answer

/** Reads a task's answer off the states of a frozen model: a learned query attends to the states,
  * as in the attentive probe of V-JEPA (https://arxiv.org/abs/2404.08471).
  *
  * The states come from one or more sources, which need not share a space. Each source is
  * normalised and attended to on its own, so that no source is read in the scale of another or
  * crowded out of a softmax by one with more states. Each block lets the query attend to every
  * source once, adds what it read, and then mixes it in an MLP, each on its own residual branch.
  */
class AttentiveProbe(params: AttentiveProbe.Params[Float32]):

  private val answerOf = AffineLayer(params.head)
  private val normaliseAnswer = LayerNorm(params.headNorm)

  /** The scores of every answer, read from the `states`, each source from the states it `holds`. */
  def apply(states: Tensor2[Context, Feature, Float32], holds: Tensor2[Source, Context, Bool]): Tensor1[Answer, Float32] =
    val sources = params.stateNorms.indices.map: source =>
      val held = holds.slice(Axis[Source].at(source))
      val readable: AttentionMask[Asked, Context] = (asked, _) => asked.vmap(Axis[Asked])(_ => held)
      (states.vmap(Axis[Context])(LayerNorm(params.stateNorms(source))), readable)
    val read = params.blocks.foldLeft(params.query): (query, block) =>
      val mlpNorm = LayerNorm(block.mlpNorm)
      val (expand, project) = (AffineLayer(block.expand), AffineLayer(block.project))
      val attended = block.attentions.zip(sources).foldLeft(query):
        case (attended, (attention, (normalised, readable))) =>
          attended + MultiHeadCustomAttention[Context, Feature, Asked, Feature, Float32](attention, readable, AttentionScore.scaledDotProduct)(normalised, query)
      attended + attended.vmap(Axis[Asked])(feature => project(gelu(expand(mlpNorm(feature)))))
    answerOf(normaliseAnswer(read.squeeze(Axis[Asked])))

object AttentiveProbe:

  case class Params[V](
      query: Tensor2[Asked, Feature, V],
      stateNorms: List[LayerNorm.Params[Feature, V]],
      blocks: List[BlockParams[V]],
      headNorm: LayerNorm.Params[Feature, V],
      head: AffineLayer.Params[Feature, Answer, V]
  )

  case class BlockParams[V](
      attentions: List[MultiHeadAttention.Params[Feature, Feature, V]],
      mlpNorm: LayerNorm.Params[Feature, V],
      expand: AffineLayer.Params[Feature, Widened, V],
      project: AffineLayer.Params[Widened, Feature, V]
  )

  object Params:

    given tensorTree: TensorTree[Params[Float32]] = TensorTree.derived
    given tree: TreeOf[Params[Float32], Float32] = TreeOf.derived

    /** @param depth How many times the query attends to the states.
      * @param features How wide the states of the frozen model are.
      * @param sources How many sources the states come from.
      * @param answers How many answers the task has.
      */
    def init(depth: Int, heads: Int, features: Int, sources: Int, answers: Int, key: Key): Params[Float32] =
      val (queryKey, blocksKey, headKey) = key.splitToTuple(3)
      val feature = Axis[Feature] -> features
      Params(
        query = Init.xavierUniform(Axis[Asked] -> 1, feature, queryKey),
        stateNorms = List.fill(sources)(LayerNorm.Params.identity(feature)),
        blocks = blocksKey.split(depth).map: blockKey =>
          val (attentionKey, expandKey, projectKey) = blockKey.splitToTuple(3)
          BlockParams(
            attentions = attentionKey.split(sources).map(MultiHeadAttention.Params.init(depth, heads, feature, feature, _)).toList,
            mlpNorm = LayerNorm.Params.identity(feature),
            expand = AffineLayer.Params.init(feature, Axis[Widened] -> features * 4, expandKey),
            project = AffineLayer.Params.init(Axis[Widened] -> features * 4, feature, projectKey)
          )
        .toList,
        headNorm = LayerNorm.Params.identity(feature),
        head = AffineLayer.Params.init(feature, Axis[Answer] -> answers, headKey)
      )
