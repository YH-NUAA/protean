import os

from protean.core.aggregate import BaseAggregate

from protean.fields import String

from protean import Domain


class Order(BaseAggregate):
    name = String()
