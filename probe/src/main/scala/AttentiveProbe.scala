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
trait Asked derives Label // The probe's own query
trait Widened derives Label // The space the probe's MLP mixes a feature in
trait Answer derives Label // What a task can answer

/** Reads a task's answer off the states of a frozen model: a learned query attends to the states,
  * as in the attentive probe of V-JEPA (https://arxiv.org/abs/2404.08471).
  *
  * Each block lets the query attend to the states once and then mixes it in an MLP, each on its
  * own residual branch. The states are normalised once, so models whose states differ in scale
  * are read alike.
  */
class AttentiveProbe(params: AttentiveProbe.Params[Float32]):

  private val normaliseState = LayerNorm(params.stateNorm)
  private val answerOf = AffineLayer(params.head)
  private val normaliseAnswer = LayerNorm(params.headNorm)

  /** The scores of every answer, read from the `states` that hold anything. */
  def apply(states: Tensor2[Context, Feature, Float32], present: Tensor1[Context, Bool]): Tensor1[Answer, Float32] =
    val readable: AttentionMask[Asked, Context] = (asked, _) => asked.vmap(Axis[Asked])(_ => present)
    val normalised = states.vmap(Axis[Context])(normaliseState)
    val read = params.blocks.foldLeft(params.query): (query, block) =>
      val attention = MultiHeadCustomAttention[Context, Feature, Asked, Feature, Float32](block.attention, readable, AttentionScore.scaledDotProduct)
      val mlpNorm = LayerNorm(block.mlpNorm)
      val (expand, project) = (AffineLayer(block.expand), AffineLayer(block.project))
      val attended = query + attention(normalised, query)
      attended + attended.vmap(Axis[Asked])(feature => project(gelu(expand(mlpNorm(feature)))))
    answerOf(normaliseAnswer(read.squeeze(Axis[Asked])))

object AttentiveProbe:

  case class Params[V](
      query: Tensor2[Asked, Feature, V],
      stateNorm: LayerNorm.Params[Feature, V],
      blocks: List[BlockParams[V]],
      headNorm: LayerNorm.Params[Feature, V],
      head: AffineLayer.Params[Feature, Answer, V]
  )

  case class BlockParams[V](
      attention: MultiHeadAttention.Params[Feature, Feature, V],
      mlpNorm: LayerNorm.Params[Feature, V],
      expand: AffineLayer.Params[Feature, Widened, V],
      project: AffineLayer.Params[Widened, Feature, V]
  )

  object Params:

    given tensorTree: TensorTree[Params[Float32]] = TensorTree.derived
    given tree: TreeOf[Params[Float32], Float32] = TreeOf.derived

    /** @param depth How many times the query attends to the states.
      * @param features How wide the states of the frozen model are.
      * @param answers How many answers the task has.
      */
    def init(depth: Int, heads: Int, features: Int, answers: Int, key: Key): Params[Float32] =
      val (queryKey, blocksKey, headKey) = key.splitToTuple(3)
      val feature = Axis[Feature] -> features
      Params(
        query = Init.xavierUniform(Axis[Asked] -> 1, feature, queryKey),
        stateNorm = LayerNorm.Params.identity(feature),
        blocks = blocksKey.split(depth).map: blockKey =>
          val (attentionKey, expandKey, projectKey) = blockKey.splitToTuple(3)
          BlockParams(
            attention = MultiHeadAttention.Params.init(depth, heads, feature, feature, attentionKey),
            mlpNorm = LayerNorm.Params.identity(feature),
            expand = AffineLayer.Params.init(feature, Axis[Widened] -> features * 4, expandKey),
            project = AffineLayer.Params.init(Axis[Widened] -> features * 4, feature, projectKey)
          )
        .toList,
        headNorm = LayerNorm.Params.identity(feature),
        head = AffineLayer.Params.init(feature, Axis[Answer] -> answers, headKey)
      )
