package d2g

import dimwit.*

export d2s.{Width, Height, Channel, Patch, Node, Pixel, Embedding, Pixels}

// Nodes are numbered in the order they are written: the number of a node is its slot.
trait NodeNumber derives Label // A number a node can be written down with, which a relationship names it by

// Edges and their properties
trait Edge derives Label // A record edge
