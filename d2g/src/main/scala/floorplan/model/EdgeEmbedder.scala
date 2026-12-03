package d2g.floorplan.model

import d2g.*
import deepwit.base.AffineLayer
import deepwit.embedder.VocabularyEmbedder
import dimwit.*
import syntheticFloorplansDataset.FloorplanEdges
import syntheticFloorplansDataset.FloorplanRelationships

import scala.language.implicitConversions

/** Transforms a floor plan's relationship into a single embedding vector: what it is, and the
  * numbers of the two nodes it relates, each read for the end it stands at.
  */
class EdgeEmbedder[V: IsFloating](params: EdgeEmbedder.Params[V]):

  private val relationship = VocabularyEmbedder(params.relationship)
  private val number = VocabularyEmbedder(params.numbers)
  private val subject = AffineLayer(params.subject)
  private val obj = AffineLayer(params.obj)

  def apply(edges: FloorplanEdges[Edge]): Tensor2[Edge, Embedding, V] =
    def numbered(ends: Tensor1[Edge, Int32]) = ends.vmap(Axis[Edge])(number)
    edges.relationship.vmap(Axis[Edge])(relationship) + numbered(edges.subject).vmap(Axis[Edge])(subject) + numbered(edges.obj).vmap(Axis[Edge])(obj)

object EdgeEmbedder:

  case class Params[V](
      relationship: VocabularyEmbedder.Params[FloorplanRelationships, Embedding, V],
      numbers: VocabularyEmbedder.Params[NodeNumber, Embedding, V],
      subject: AffineLayer.Params[Embedding, Embedding, V],
      obj: AffineLayer.Params[Embedding, Embedding, V]
  )

  object Params:
    given tensorTree: TensorTree[Params[Float32]] = TensorTree.derived
    given tree: TreeOf[Params[Float32], Float32] = TreeOf.derived
