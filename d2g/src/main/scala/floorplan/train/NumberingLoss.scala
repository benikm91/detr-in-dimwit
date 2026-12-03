package d2g.floorplan.train

import d2g.*
import d2s.model.*
import d2s.train.*
import dimwit.*
import syntheticFloorplansDataset.FloorplanClass
import syntheticFloorplansDataset.FloorplanClasses
import syntheticFloorplansDataset.FloorplanNodes

import scala.language.implicitConversions

/** What numbering a floor plan's nodes costs: whichever node a slot answers with, its number is
  * the slot, so every slot that holds a node is charged for any other. Weighed as
  * [[d2s.floorplan.train.RemainingNodeLoss]] weighs the nodes, so that the two add up.
  */
def numberingLoss[V: IsFloating](numbers: Tensor3[PoolQuery, Node, NodeNumber, V], target: FloorplanNodes[Node], vtype: VType[V]): Tensor0[V] =
  require(numbers.shape(Axis[PoolQuery]) == 2, "the loss pairs two answers")
  val holdsNode = FloorplanClass.indicator(vtype)(_.isNode).slice(Axis[FloorplanClasses].at(target.nodeClass))
  def ownNumberMissed(scores: Tensor2[Node, NodeNumber, V]) = logNormalizer(scores) - scores.diagonal(Axis[Node])
  val missed = numbers.vmap(Axis[PoolQuery])(ownNumberMissed).sum(Axis[PoolQuery])
  (missed * holdsNode).sum / ((holdsNode.sum + 1f) * 2f)
